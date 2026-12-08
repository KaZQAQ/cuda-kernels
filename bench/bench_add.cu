// D2 测量脚手架：找出这台机器的"可达峰值"，再判断各个实现离它有多远。
// 你会看到三件事：
//   1. cudaMemcpy 的 D2D 速度 = 硬件真实可达带宽（比理论值低一截）
//   2. n 小的时候带宽虚高（数据装进 L2 了）
//   3. 向量化到底有没有用，取决于你有没有撞墙

#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <cuda_runtime.h>

#include "kernels.h"
#include "timing.h"

static constexpr double PEAK_BW_GBS = 272.0;  // 4060 Laptop 理论值

static float* d_a = nullptr;
static float* d_b = nullptr;
static float* d_out = nullptr;
static int    g_n = 0;
static int    g_block = 256;

static void run_naive()   { add_naive  (d_a, d_b, d_out, g_n, g_block); }
static void run_vec4()    { add_vec4   (d_a, d_b, d_out, g_n, g_block); }
static void run_vec4_gs() { add_vec4_gs(d_a, d_b, d_out, g_n, g_block, 0); }
static void run_memcpy()  {
    cudaMemcpy(d_out, d_a, (size_t)g_n * sizeof(float), cudaMemcpyDeviceToDevice);
}

struct Variant {
    const char* name;
    void (*run)();
    double streams;   // 每个元素被读/写的次数：add=3, copy=2
    bool   is_add;    // 需要做正确性对拍
};

static Variant kVars[] = {
    {"memcpy(ref)", run_memcpy,  2.0, false},
    {"naive",       run_naive,   3.0, true},
    {"vec4",        run_vec4,    3.0, true},
    {"vec4+gs",     run_vec4_gs, 3.0, true},
};

// 只在 1M 元素上对拍一次，省时间；tail 用 n%4!=0 的尺寸覆盖
static bool verify(Variant& v, int n) {
    g_n = n;
    g_block = 256;
    std::vector<float> h_a(n), h_b(n), h_out(n, 0.0f);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int i = 0; i < n; ++i) { h_a[i] = dist(rng); h_b[i] = dist(rng); }

    cudaMemcpy(d_a, h_a.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    v.run();
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { std::printf("    %s 执行失败: %s\n", v.name, cudaGetErrorString(e)); return false; }
    cudaMemcpy(h_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < n; ++i) {
        if (h_out[i] != h_a[i] + h_b[i]) {
            if (bad < 3) std::printf("    %s mismatch @ %d\n", v.name, i);
            ++bad;
        }
    }
    if (bad) { std::printf("    %s: %d / %d 个元素错误\n", v.name, bad, n); return false; }
    return true;
}

int main() {
    cudaSetDevice(0);
    const int max_n = 1 << 26;  // 256M floats = 1 GB / array
    cudaMalloc(&d_a, (size_t)max_n * sizeof(float));
    cudaMalloc(&d_b, (size_t)max_n * sizeof(float));
    cudaMalloc(&d_out, (size_t)max_n * sizeof(float));

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    {
        std::vector<float> h_a(max_n), h_b(max_n);
        for (int i = 0; i < max_n; ++i) { h_a[i] = dist(rng); h_b[i] = dist(rng); }
        cudaMemcpy(d_a, h_a.data(), (size_t)max_n * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, h_b.data(), (size_t)max_n * sizeof(float), cudaMemcpyHostToDevice);
    }

    std::printf("\n===== 正确性（含 n%%4!=0 的尾巴）=====\n");
    for (auto& v : kVars) {
        if (!v.is_add) continue;
        bool ok = verify(v, (1 << 20) + 3);
        std::printf("  %-10s %s\n", v.name, ok ? "PASS" : "FAIL");
    }

    const int nvals[] = {
        1 << 20,          //  4 MB/array，工作集 12 MB —— 装得进 L2
        1 << 22,          // 16 MB/array，工作集 48 MB —— 勉强超过
        (1 << 22) + 3,    // 尾巴测试
        1 << 26,          // 256 MB/array，工作集 768 MB —— 完全在 HBM
    };
    const int blks[] = {128, 256, 512, 1024};

    for (int n : nvals) {
        g_n = n;
        const double ws_mb = 3.0 * n * sizeof(float) / 1e6;
        std::printf("\n===== n = %d (工作集 %.0f MB) =====\n", n, ws_mb);
        std::printf("  %-12s %6s %12s %8s\n", "variant", "block", "GB/s", "%peak");

        for (int b : blks) {
            g_block = b;
            for (auto& v : kVars) {
                if (!v.is_add) continue;  // memcpy 只在下面单独测一次
                const double bytes = v.streams * n * sizeof(float);
                int warm = 20, iters = (n <= (1 << 22)) ? 100 : 50;
                float ms = median_time_ms(v.run, warm, iters);
                double gbs = bytes / (ms * 1e-3) / 1e9;
                std::printf("  %-12s %6d %12.1f %8.1f\n", v.name, b, gbs, 100.0 * gbs / PEAK_BW_GBS);
            }
        }

        // memcpy 参考线：每个 n 只测一次
        {
            const double bytes = kVars[0].streams * n * sizeof(float);
            float ms = median_time_ms(run_memcpy, 10, 30);
            double gbs = bytes / (ms * 1e-3) / 1e9;
            std::printf("  %-12s %6s %12.1f %8.1f   <- 硬件可达带宽\n",
                        "memcpy(ref)", "-", gbs, 100.0 * gbs / PEAK_BW_GBS);
        }
    }

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
    std::printf("\n");
    return 0;
}
