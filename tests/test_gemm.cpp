// D4 正确性测试：CPU 用 double 累加做真值，GPU 用 float。
// 容差取相对 1e-3 —— K 方向的 float 累加误差在 1e-6 量级，留够余量。

#include <cstdio>
#include <vector>
#include <cmath>
#include <random>
#include <cuda_runtime.h>

#include "kernels.h"

struct Fn {
    const char* name;
    void (*call)(const float*, const float*, float*, int, int, int);
};

static Fn kFns[] = {
    {"gemm_naive", [](const float* A, const float* B, float* C, int M, int N, int K) {
                        gemm_naive(A, B, C, M, N, K, 16);
                    }},
    {"gemm_smem",  [](const float* A, const float* B, float* C, int M, int N, int K) {
                        gemm_smem(A, B, C, M, N, K, 32);
                    }},
    {"gemm_reg",   gemm_reg},
};

struct Shape { int M, N, K; };

// 覆盖：方阵、非方阵、非 2 的幂、比 tile 小、恰好一个 tile、tile+1
static const Shape kShapes[] = {
    {512, 512, 512},
    {256, 256, 256},
    {1000, 777, 555},   // 三个维度都不是 tile 的倍数
    {777, 1000, 555},
    {127, 129, 131},    // 质数尺寸
    {64, 64, 16},       // K 小于 BK
    {17, 19, 23},       // 比 tile 小
    {1, 1, 1},
    {1, 64, 1},
    {64, 1, 1},
    {33, 33, 33},       // tile + 1
};

int main() {
    int total_fail = 0;

    for (auto& fn : kFns) {
        int fail = 0;
        std::printf("\n[%s]\n", fn.name);

        for (auto& s : kShapes) {
            const int M = s.M, N = s.N, K = s.K;

            std::mt19937 rng(123);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> hA((size_t)M * K), hB((size_t)K * N);
            for (auto& v : hA) v = dist(rng);
            for (auto& v : hB) v = dist(rng);

            // CPU 真值：double 累加
            std::vector<float> ref((size_t)M * N);
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < N; ++j) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)hA[(size_t)i * K + k] * hB[(size_t)k * N + j];
                    ref[(size_t)i * N + j] = (float)acc;
                }
            }

            float *dA, *dB, *dC;
            cudaMalloc(&dA, (size_t)M * K * 4);
            cudaMalloc(&dB, (size_t)K * N * 4);
            cudaMalloc(&dC, (size_t)M * N * 4);
            cudaMemcpy(dA, hA.data(), (size_t)M * K * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dB, hB.data(), (size_t)K * N * 4, cudaMemcpyHostToDevice);
            cudaMemset(dC, 0, (size_t)M * N * 4);

            fn.call(dA, dB, dC, M, N, K);
            cudaError_t e = cudaDeviceSynchronize();

            std::vector<float> got((size_t)M * N);
            cudaMemcpy(got.data(), dC, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            int bad = 0;
            size_t first_bad = 0;
            float worst = 0.0f;
            for (size_t idx = 0; idx < got.size(); ++idx) {
                const float r = ref[idx];
                const float diff = std::fabs(got[idx] - r);
                const float tol = 1e-3f * std::fmax(1.0f, std::fabs(r));
                if (diff > tol) {
                    if (!bad) first_bad = idx;
                    ++bad;
                    worst = std::fmax(worst, diff);
                }
            }

            if (bad || e != cudaSuccess) {
                ++fail;
                std::printf("  M=%-5d N=%-5d K=%-5d  FAIL  bad=%-6d first_bad=%-8zu worst=%.3e %s\n",
                            M, N, K, bad, first_bad, worst,
                            e != cudaSuccess ? cudaGetErrorString(e) : "");
            }
            cudaFree(dA); cudaFree(dB); cudaFree(dC);
        }

        if (fail == 0) std::printf("  all %d shapes PASS\n", (int)(sizeof(kShapes) / sizeof(Shape)));
        total_fail += fail;
    }

    std::printf("\n%s\n\n", total_fail ? "有失败用例" : "全部通过");
    return total_fail ? 1 : 0;
}
