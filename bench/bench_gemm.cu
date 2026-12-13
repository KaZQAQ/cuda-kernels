// D4 性能测量：自己的三个版本 vs cuBLAS。
//
// 读法：
//   1. GFLOPS 与 "%cuBLAS" —— 你的实现离工业级库有多远
//   2. "%peak" —— 离这台机器的 FP32 理论峰值有多远
//   3. naive 只在小尺寸上跑（4096³ 它会跑到分钟级，那是浪费时间）
//
// 每次计时前都先抽查若干元素，错了就 SKIP，不输出无意义的性能数字。

#include <cstdio>
#include <vector>
#include <cmath>
#include <random>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "kernels.h"
#include "timing.h"

static float *dA = nullptr, *dB = nullptr, *dC = nullptr;
static int gM = 0, gN = 0, gK = 0;
static std::vector<float> hA, hB;

static cublasHandle_t gHandle = nullptr;
static float gAlpha = 1.0f, gBeta = 0.0f;

static void run_naive()  { gemm_naive(dA, dB, dC, gM, gN, gK, 16); }
static void run_smem()   { gemm_smem (dA, dB, dC, gM, gN, gK, 32); }
static void run_reg()    { gemm_reg  (dA, dB, dC, gM, gN, gK); }

// cuBLAS 是列主序。要算行主序的 C = A*B，交换 A/B 并交换 M/N：
//   col-major 角度：C^T = B^T * A^T
static void run_cublas() {
    cublasSgemm(gHandle, CUBLAS_OP_N, CUBLAS_OP_N,
                gN, gM, gK,
                &gAlpha, dB, gN,
                         dA, gK,
                &gBeta,  dC, gN);
}

static bool verify(void (*run)()) {
    cudaMemset(dC, 0, (size_t)gM * gN * sizeof(float));
    run();
    if (cudaDeviceSynchronize() != cudaSuccess) return false;

    std::vector<float> got((size_t)gM * gN);
    cudaMemcpy(got.data(), dC, (size_t)gM * gN * sizeof(float), cudaMemcpyDeviceToHost);

    // 抽查 6 个点，用 double 在 CPU 上算点积
    const int pts[][2] = {{0, 0}, {1, 1}, {gM / 2, gN / 2}, {gM - 1, gN - 1},
                          {gM / 3, gN / 3}, {gM - 2, gN - 2}};
    for (auto& p : pts) {
        const int i = p[0], j = p[1];
        if (i < 0 || i >= gM || j < 0 || j >= gN) continue;
        double acc = 0.0;
        for (int k = 0; k < gK; ++k)
            acc += (double)hA[(size_t)i * gK + k] * hB[(size_t)k * gN + j];
        const float ref = (float)acc;
        if (std::fabs(got[(size_t)i * gN + j] - ref) > 1e-3f * std::fmax(1.0f, std::fabs(ref)))
            return false;
    }
    return true;
}

static int iters_for(int n) {
    if (n <= 512)  return 10;
    if (n <= 1024) return 5;
    if (n <= 2048) return 3;
    return 2;
}

struct Variant {
    const char* name;
    void (*run)();
    bool heavy;      // naive：大尺寸跳过
    bool is_cublas;
};

static Variant kVars[] = {
    {"naive",  run_naive,  true,  false},
    {"smem",   run_smem,   false, false},
    {"reg",    run_reg,    false, false},
    {"cuBLAS", run_cublas, false, true},
};

int main() {
    cudaSetDevice(0);
    cublasCreate(&gHandle);

    int dev = 0;
    cudaGetDevice(&dev);
    int sm = 0, clock_khz = 0;
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);
    // sm_89：每 SM 128 个 FP32 核心，每周期 2 FLOP（FMA）
    const double peak_tflops = (double)sm * 128.0 * 2.0 * (double)clock_khz * 1e3 / 1e12;

    std::printf("\nSM=%d, 时钟=%.2f GHz, FP32 理论峰值 ≈ %.2f TFLOPS\n",
                sm, clock_khz / 1e6, peak_tflops);

    const int sizes[] = {512, 1024, 2048, 4096};

    for (int n : sizes) {
        gM = gN = gK = n;
        const size_t sz = (size_t)n * n;

        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        cudaMalloc(&dA, sz * sizeof(float));
        cudaMalloc(&dB, sz * sizeof(float));
        cudaMalloc(&dC, sz * sizeof(float));

        hA.resize(sz);
        hB.resize(sz);
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : hA) v = dist(rng);
        for (auto& v : hB) v = dist(rng);
        cudaMemcpy(dA, hA.data(), sz * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB.data(), sz * sizeof(float), cudaMemcpyHostToDevice);

        const double flops = 2.0 * (double)n * n * n;
        const int iters = iters_for(n);

        std::printf("\n===== GEMM %d x %d x %d (%.2f GFLOP) =====\n", n, n, n, flops / 1e9);
        std::printf("  %-8s %10s %10s %10s  %s\n", "variant", "GFLOPS", "%cuBLAS", "%peak", "verify");

        // 先跑 cuBLAS，拿到本轮的基准
        double cublas_gflops = 0.0;
        if (verify(run_cublas)) {
            float ms = median_time_ms(run_cublas, 1, iters);
            cublas_gflops = flops / (ms * 1e-3) / 1e9;
            std::printf("  %-8s %10.1f %10s %9.1f%%  PASS\n",
                        "cuBLAS", cublas_gflops, "1.00",
                        100.0 * (cublas_gflops / 1e3) / peak_tflops);
        } else {
            std::printf("  %-8s %10s %10s %10s  SKIP (verify FAIL)\n", "cuBLAS", "-", "-", "-");
        }

        for (auto& v : kVars) {
            if (v.is_cublas) continue;
            if (v.heavy && n > 1024) {
                std::printf("  %-8s %10s %10s %10s  SKIP (太大)\n", v.name, "-", "-", "-");
                continue;
            }
            if (!verify(v.run)) {
                std::printf("  %-8s %10s %10s %10s  SKIP (verify FAIL)\n", v.name, "-", "-", "-");
                continue;
            }
            float ms = median_time_ms(v.run, 1, iters);
            const double gflops = flops / (ms * 1e-3) / 1e9;
            const double rel = cublas_gflops > 0 ? gflops / cublas_gflops : 0.0;
            std::printf("  %-8s %10.1f %10.2f %9.1f%%  PASS\n",
                        v.name, gflops, rel, 100.0 * (gflops / 1e3) / peak_tflops);
        }
    }

    std::printf("\n");
    cublasDestroy(gHandle);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}
