// D3 性能测量：同一进程内横向比较三个版本，并给出 memcpy 可达带宽参照。
//
// 读法：
//   1. 先看 naive -> smem 的跃升（合并访存的价值）
//   2. 再看 smem -> smem_pad 的跃升（消除 bank conflict 的价值）
//   3. 最后看 smem_pad 离 memcpy 还有多远
//
// 两个防坑设计：
//   - 每次验证前先 memset 输出缓冲区，否则"什么都没做的 kernel"会继承上一次的正确结果
//   - 全量比对 16.7M 个元素，不做抽样；抽样会让"只算了一部分"的 kernel 蒙混过关

#include <cstdio>
#include <vector>
#include <random>
#include <cuda_runtime.h>

#include "kernels.h"
#include "timing.h"

static constexpr double PEAK_BW_GBS = 272.0;

static float* d_in = nullptr;
static float* d_out = nullptr;
static int g_rows = 0, g_cols = 0, g_block = 32;
static std::vector<float> h_in;   // CPU 侧真值，只拷一次

static void run_naive()    { transpose_naive   (d_in, d_out, g_rows, g_cols, g_block); }
static void run_smem()     { transpose_smem    (d_in, d_out, g_rows, g_cols, g_block); }
static void run_smem_pad() { transpose_smem_pad(d_in, d_out, g_rows, g_cols, g_block); }
static void run_memcpy()   {
    cudaMemcpy(d_out, d_in, (size_t)g_rows * g_cols * sizeof(float), cudaMemcpyDeviceToDevice);
}

struct Variant {
    const char* name;
    void (*run)();
};

static Variant kVars[] = {
    {"naive",    run_naive},
    {"smem",     run_smem},
    {"smem_pad", run_smem_pad},
};

// 全量校验：先清零输出，再跑，再逐元素比对
static bool verify_all(Variant& v, size_t* first_bad = nullptr) {
    const size_t n = (size_t)g_rows * g_cols;
    cudaMemset(d_out, 0, n * sizeof(float));
    v.run();
    if (cudaDeviceSynchronize() != cudaSuccess) return false;

    std::vector<float> h_out(n);
    cudaMemcpy(h_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost);

    for (int c = 0; c < g_cols; ++c) {
        for (int r = 0; r < g_rows; ++r) {
            const size_t idx = (size_t)c * g_rows + r;
            if (h_out[idx] != h_in[(size_t)r * g_cols + c]) {
                if (first_bad) *first_bad = idx;
                return false;
            }
        }
    }
    return true;
}

int main() {
    cudaSetDevice(0);

    const int rows = 4096, cols = 4096;
    g_rows = rows;
    g_cols = cols;
    const size_t n = (size_t)rows * cols;

    cudaMalloc(&d_in, n * sizeof(float));
    cudaMalloc(&d_out, n * sizeof(float));

    h_in.resize(n);
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) h_in[i] = dist(rng);
    cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    const double bytes = 2.0 * (double)n * sizeof(float);   // 读 N + 写 N

    std::printf("\n===== transpose %d x %d (总流量 %.0f MB) =====\n", rows, cols, bytes / 1e6);
    std::printf("  %-10s %6s %10s %8s  %s\n", "variant", "block", "GB/s", "%peak", "verify");

    for (int b : {16, 32}) {
        g_block = b;
        for (auto& v : kVars) {
            size_t bad_at = 0;
            bool ok = verify_all(v, &bad_at);
            if (!ok) {
                std::printf("  %-10s %6d %10s %7s  SKIP (首个错误 idx=%zu)\n",
                            v.name, b, "-", "-", bad_at);
                continue;
            }
            float ms = median_time_ms(v.run, 10, 30);
            double gbs = bytes / (ms * 1e-3) / 1e9;
            std::printf("  %-10s %6d %10.1f %7.1f%%  PASS\n",
                        v.name, b, gbs, 100.0 * gbs / PEAK_BW_GBS);
        }
    }

    {
        float ms = median_time_ms(run_memcpy, 10, 30);
        double gbs = bytes / (ms * 1e-3) / 1e9;
        std::printf("  %-10s %6s %10.1f %7.1f%%  <- 参考上限\n",
                    "memcpy", "-", gbs, 100.0 * gbs / PEAK_BW_GBS);
    }

    std::printf("\n");
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
