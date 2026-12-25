// D6 正确性测试：TF32 只有 10 位尾数，容差必须比 FP32 宽得多。
// 真值仍然用 CPU double 算，这样才能看出"是精度损失还是逻辑错误"。

#include <cstdio>
#include <vector>
#include <cmath>
#include <random>
#include <cuda_runtime.h>

#include "kernels.h"
#include "gemm_tc_variants.h"
#include <cstdlib>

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
    {511, 193, 15}, {512, 193, 16}, {513, 193, 17},
    {641, 196, 32}, {1025, 129, 65}, // partial final group, aligned and odd K
    {63, 65, 4}, {65, 63, 5},
};

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

static bool empty_inputs() {
    gemm_tc(nullptr, nullptr, nullptr, 0, 23, 16);
    gemm_tc(nullptr, nullptr, nullptr, 12, 0, 16);
    check(cudaGetLastError());
    float* c;
    float result[15];
    check(cudaMalloc(&c, sizeof(result)));
    check(cudaMemset(c, 0xff, sizeof(result)));
    gemm_tc(nullptr, nullptr, c, 3, 5, 0);
    check(cudaMemcpy(result, c, sizeof(result), cudaMemcpyDeviceToHost));
    check(cudaFree(c));
    for (float x : result) if (x != 0.f) return false;
    return true;
}

int main() {
    int total_fail = 0;
    if (!empty_inputs()) return 1;
    if (select_gemm_tc(1, 4096, 4096) != TcVariant::Baseline ||
        select_gemm_tc(2048, 2048, 2048) != TcVariant::Padded ||
        select_gemm_tc(511, 4096, 4096) != TcVariant::Padded ||
        select_gemm_tc(512, 4096, 4096) != TcVariant::GroupedPadded ||
        select_gemm_tc(4096, 3072, 3071) != TcVariant::Padded ||
        select_gemm_tc(3072, 3072, 3072) != TcVariant::GroupedPadded) {
        std::fprintf(stderr, "Unexpected dispatch policy\n");
        return 1;
    }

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

        float *dA, *dB, *storage;
        check(cudaMalloc(&dA, hA.size() * sizeof(float)));
        check(cudaMalloc(&dB, hB.size() * sizeof(float)));
        const size_t bytes = ref.size() * sizeof(float);
        constexpr size_t guard = 64;
        check(cudaMalloc(&storage, bytes + 2 * guard * sizeof(float)));
        float* dC = storage + guard;
        std::vector<float> guards(2 * guard);
        check(cudaMemcpy(dA, hA.data(), hA.size()*sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(dB, hB.data(), hB.size()*sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> got(ref.size()), baseline;
        for (int path = 0; path <= 4; ++path) {
            // Poison C to detect missing stores in partial groups and boundary tiles.
            check(cudaMemset(storage, 0xff, bytes + 2 * guard * sizeof(float)));
            if (path == 4) gemm_tc(dA, dB, dC, M, N, K);
            else gemm_tc_variant(dA, dB, dC, M, N, K, static_cast<TcVariant>(path));
            check(cudaGetLastError());
            check(cudaMemcpy(got.data(), dC, bytes, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(guards.data(), storage, guard * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(guards.data()+guard, dC+ref.size(), guard * sizeof(float),
                             cudaMemcpyDeviceToHost));
            for (float v : guards) {
                if (!std::isnan(v)) {
                    std::fprintf(stderr, "Output guard overwritten, path %d\n", path);
                    return 1;
                }
            }
            if (path == 0) baseline = got;
            size_t bad = 0;
            for (size_t idx = 0; idx < ref.size(); ++idx) {
                const float diff = std::fabs(got[idx] - ref[idx]);
                const float tol = ATOL + RTOL * std::fabs(ref[idx]);
                if (!std::isfinite(diff) || diff > tol || got[idx] != baseline[idx]) ++bad;
            }
            if (bad) ++total_fail;
            std::printf("M=%d N=%d K=%d path=%d bad=%zu %s\n",
                        M, N, K, path, bad, bad ? "FAIL" : "PASS");
        }
        check(cudaFree(dA));
        check(cudaFree(dB));
        check(cudaFree(storage));
    }

    std::printf("\n%s\n\n", total_fail ? "有失败用例" : "全部通过");
    return total_fail ? 1 : 0;
}
