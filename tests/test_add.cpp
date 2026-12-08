#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <cuda_runtime.h>

#include "kernels.h"
#include "timing.h"

// RTX 4060 Laptop 理论峰值显存带宽。按你的显存颗粒标称值改（128-bit GDDR6 @ 17Gbps ≈ 272 GB/s）
static constexpr double PEAK_BW_GBS = 272.0;

static int g_n = 1 << 24;  // 16M floats = 64 MB per array

static float* d_a = nullptr;
static float* d_b = nullptr;
static float* d_out = nullptr;

static void run_add() { add_naive(d_a, d_b, d_out, g_n); }

static bool check(const std::vector<float>& a, const std::vector<float>& b,
                  const std::vector<float>& out) {
    // float 加法是确定性的，所以这里要求逐位相等，不留容差。
    // 以后做 GEMM / softmax 才需要用 dtype 相关的容差。
    int bad = 0;
    for (int i = 0; i < g_n; ++i) {
        if (out[i] != a[i] + b[i]) {
            if (bad < 5) {
                std::printf("    mismatch @ %d: got %g, want %g\n",
                            i, out[i], a[i] + b[i]);
            }
            ++bad;
        }
    }
    if (bad) std::printf("    共 %d / %d 个元素错误\n", bad, g_n);
    return bad == 0;
}

int main() {
    cudaSetDevice(0);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_a(g_n), h_b(g_n), h_out(g_n, 0.0f);
    for (int i = 0; i < g_n; ++i) { h_a[i] = dist(rng); h_b[i] = dist(rng); }

    cudaMalloc(&d_a, g_n * sizeof(float));
    cudaMalloc(&d_b, g_n * sizeof(float));
    cudaMalloc(&d_out, g_n * sizeof(float));
    cudaMemcpy(d_a, h_a.data(), g_n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), g_n * sizeof(float), cudaMemcpyHostToDevice);

    run_add();
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::printf("  kernel 执行失败: %s\n", cudaGetErrorString(err));
        return 1;
    }
    cudaMemcpy(h_out.data(), d_out, g_n * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = check(h_a, h_b, h_out);

    if (!ok) {
        // 铁律：正确性没过，性能数字没有任何意义（甚至可能快得离谱）。
        std::printf("\n  正确性未通过，跳过性能测量。先把 kernel 写对。\n\n");
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
        return 1;
    }

    // 一次 add 搬运 3 个数组：读 a、读 b、写 out
    const double bytes = 3.0 * g_n * sizeof(float);
    float ms = median_time_ms(run_add);
    double gbs = bytes / (ms * 1e-3) / 1e9;
    double pct = 100.0 * gbs / PEAK_BW_GBS;

    std::printf("\n  n = %d (%.0f MB 数据搬运), 中位耗时 %.3f ms\n\n", g_n,
                bytes / 1e6, ms);
    print_row("add_naive", gbs, pct, ok);

    std::printf("\n  参考：理论峰值 %.0f GB/s；实际可达值用 make bench 里的 memcpy 行看\n\n", PEAK_BW_GBS);

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
    return 0;
}
