// D6 性能对比：FP32 的 reg 版 vs Tensor Core 版 vs cuBLAS（FP32 / TF32 两种模式）
//
// 注意：cuBLAS 的两行要分开看
//   cuBLAS(FP32) —— 和 reg 版公平对比
//   cuBLAS(TF32) —— 和 tc 版公平对比
// 拿 tc 去比 cuBLAS(FP32) 是耍赖。
//
// 用法：LD_LIBRARY_PATH=/usr/lib/wsl/lib ./bench_tc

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

static void run_reg() { gemm_reg(dA, dB, dC, gM, gN, gK); }
static void run_tc()  { gemm_tc (dA, dB, dC, gM, gN, gK); }

static void run_cublas_fp32() {
    cublasSetMathMode(gHandle, CUBLAS_DEFAULT_MATH);
    cublasSgemm(gHandle, CUBLAS_OP_N, CUBLAS_OP_N, gN, gM, gK,
                &gAlpha, dB, gN, dA, gK, &gBeta, dC, gN);
}
static void run_cublas_tf32() {
    cublasSetMathMode(gHandle, CUBLAS_TF32_TENSOR_OP_MATH);
    cublasSgemm(gHandle, CUBLAS_OP_N, CUBLAS_OP_N, gN, gM, gK,
                &gAlpha, dB, gN, dA, gK, &gBeta, dC, gN);
}

static bool verify(void (*run)(), float rtol) {
    cudaMemset(dC, 0, (size_t)gM * gN * sizeof(float));
    run();
    if (cudaDeviceSynchronize() != cudaSuccess) return false;

    std::vector<float> got((size_t)gM * gN);
    cudaMemcpy(got.data(), dC, (size_t)gM * gN * sizeof(float), cudaMemcpyDeviceToHost);

    const int pts[][2] = {{0, 0}, {1, 1}, {gM / 2, gN / 2}, {gM - 1, gN - 1},
                          {gM / 3, gN / 3}, {gM - 2, gN - 2}};
    for (auto& p : pts) {
        const int i = p[0], j = p[1];
        if (i < 0 || i >= gM || j < 0 || j >= gN) continue;
        double acc = 0.0;
        for (int k = 0; k < gK; ++k)
            acc += (double)hA[(size_t)i * gK + k] * hB[(size_t)k * gN + j];
        const float ref = (float)acc;
        const auto diff = std::fabs(got[(size_t)i * gN + j] - ref);
        if (!std::isfinite(diff) || diff > rtol * std::fmax(1.0f, std::fabs(ref)))
            return false;
    }
    return true;
}

int main() {
    cudaSetDevice(0);
    cublasCreate(&gHandle);

    int dev = 0;
    cudaGetDevice(&dev);
    int sm = 0, clock_khz = 0;
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);
    const double peak_tflops = (double)sm * 128.0 * 2.0 * (double)clock_khz * 1e3 / 1e12;

    std::printf("\nFP32 理论峰值 ≈ %.2f TFLOPS（TF32 Tensor Core 约 2 倍）\n", peak_tflops);

    const int sizes[] = {512, 1024, 2048, 4096};

    for (int n : sizes) {
        gM = gN = gK = n;
        const size_t sz = (size_t)n * n;

        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        cudaMalloc(&dA, sz * sizeof(float));
        cudaMalloc(&dB, sz * sizeof(float));
        cudaMalloc(&dC, sz * sizeof(float));

        hA.resize(sz); hB.resize(sz);
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : hA) v = dist(rng);
        for (auto& v : hB) v = dist(rng);
        cudaMemcpy(dA, hA.data(), sz * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB.data(), sz * sizeof(float), cudaMemcpyHostToDevice);

        const double flops = 2.0 * (double)n * n * n;
        const int iters = (n <= 512) ? 10 : (n <= 1024 ? 5 : (n <= 2048 ? 3 : 2));

        std::printf("\n===== GEMM %d x %d x %d (%.2f GFLOP) =====\n", n, n, n, flops / 1e9);
        std::printf("  %-14s %10s %10s %s\n", "variant", "GFLOPS", "%peak", "verify");

        struct V { const char* name; void (*run)(); float tol; };
        const V vs[] = {
            {"cublas(FP32)", run_cublas_fp32, 1e-3f},
            {"reg(FP32)",    run_reg,         1e-3f},
            {"cublas(TF32)", run_cublas_tf32, 3e-2f},
            {"tc(TF32)",     run_tc,          3e-2f},
        };

        for (auto& v : vs) {
            if (!verify(v.run, v.tol)) {
                std::printf("  %-14s %10s %10s SKIP (verify FAIL)\n", v.name, "-", "-");
                continue;
            }
            float ms = median_time_ms(v.run, 2, iters);
            double gflops = flops / (ms * 1e-3) / 1e9;
            std::printf("  %-14s %10.1f %9.1f%% PASS\n",
                        v.name, gflops, 100.0 * (gflops / 1e3) / peak_tflops);
        }
    }

    std::printf("\n");
    cublasDestroy(gHandle);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    return 0;
}
