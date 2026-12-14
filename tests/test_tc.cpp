// D6 正确性测试：TF32 只有 10 位尾数，容差必须比 FP32 宽得多。
// 真值仍然用 CPU double 算，这样才能看出"是精度损失还是逻辑错误"。

#include <cstdio>
#include <vector>
#include <cmath>
#include <random>
#include <cuda_runtime.h>

#include "kernels.h"

// TF32 相对误差量级 1e-3，K 方向累加后会放大
static const float RTOL = 2e-2f;
static const float ATOL = 2e-2f;

struct Shape { int M, N, K; };

static const Shape kShapes[] = {
    {16, 8, 8},        // 最小可测单元：一个 mma，先过这个
    {64, 64, 16},      // 一个完整 block 的 tile
    {33, 33, 33},      // 非对齐
    {127, 129, 131},   // 质数
    {256, 256, 256},
    {512, 512, 512},
    {1000, 777, 555},  // 三个维度都不是 8 的倍数
    {777, 1000, 555},
    {1, 1, 1},
    {1, 64, 1},
    {64, 1, 1},
    {8, 8, 8},
    {16, 16, 16},
};

int main() {
    int total_fail = 0;

    for (auto& s : kShapes) {
        const int M = s.M, N = s.N, K = s.K;

        std::mt19937 rng(123);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> hA((size_t)M * K), hB((size_t)K * N);
        for (auto& v : hA) v = dist(rng);
        for (auto& v : hB) v = dist(rng);

        // CPU 真值（double 累加）
        std::vector<float> ref((size_t)M * N);
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k)
                    acc += (double)hA[(size_t)i * K + k] * hB[(size_t)k * N + j];
                ref[(size_t)i * N + j] = (float)acc;
            }

        float *dA, *dB, *dC;
        cudaMalloc(&dA, (size_t)M * K * 4);
        cudaMalloc(&dB, (size_t)K * N * 4);
        cudaMalloc(&dC, (size_t)M * N * 4);
        cudaMemcpy(dA, hA.data(), (size_t)M * K * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dB, hB.data(), (size_t)K * N * 4, cudaMemcpyHostToDevice);
        cudaMemset(dC, 0, (size_t)M * N * 4);

        gemm_tc(dA, dB, dC, M, N, K);
        cudaError_t e = cudaDeviceSynchronize();

        std::vector<float> got((size_t)M * N);
        cudaMemcpy(got.data(), dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

        int bad = 0;
        size_t first_bad = 0;
        float worst_rel = 0.0f;
        for (size_t idx = 0; idx < got.size(); ++idx) {
            const float r = ref[idx];
            const float diff = std::fabs(got[idx] - r);
            const float tol = ATOL + RTOL * std::fabs(r);
            if (diff > tol) {
                if (!bad) first_bad = idx;
                ++bad;
                worst_rel = std::fmax(worst_rel, diff / std::fmax(1.0f, std::fabs(r)));
            }
        }

        const bool ok = (bad == 0) && (e == cudaSuccess);
        if (!ok) ++total_fail;
        std::printf("  M=%-5d N=%-5d K=%-5d  %s  bad=%-6d first_bad=%-8zu worst_rel=%.2e %s\n",
                    M, N, K, ok ? "PASS" : "FAIL", bad, first_bad, worst_rel,
                    e != cudaSuccess ? cudaGetErrorString(e) : "");
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    std::printf("\n%s\n\n", total_fail ? "有失败用例" : "全部通过");
    return total_fail ? 1 : 0;
}
