// D7 正确性测试：CPU 用 double 算真值，GPU 两种实现对比。
// 覆盖：causal 开关、非方阵 Sq/Sk、D 不是 32 的倍数、Sq=1。

#include <cstdio>
#include <vector>
#include <cmath>
#include <random>
#include <cuda_runtime.h>

#include "kernels.h"

struct Shape { int Sq, Sk, D; };

static const Shape kShapes[] = {
    {1, 1, 4},
    {7, 5, 8},
    {16, 16, 32},
    {33, 47, 16},
    {64, 32, 64},
    {64, 64, 64},
    {128, 128, 64},
    {200, 150, 32},
    {256, 256, 64},
    {512, 512, 64},
};

struct Fn { const char* name; void (*call)(const float*, const float*, const float*, float*, int, int, int, bool); };

static Fn kFns[] = {
    {"naive", attention_naive},
    {"flash", attention_flash},
};

int main() {
    int total_fail = 0;

    for (auto& s : kShapes) {
        const int Sq = s.Sq, Sk = s.Sk, D = s.D;
        const float scale = 1.0f / sqrtf((float)D);

        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> hQ((size_t)Sq * D), hK((size_t)Sk * D), hV((size_t)Sk * D);
        for (auto& v : hQ) v = dist(rng);
        for (auto& v : hK) v = dist(rng);
        for (auto& v : hV) v = dist(rng);

        float *dQ, *dK, *dV, *dO;
        cudaMalloc(&dQ, hQ.size() * 4);
        cudaMalloc(&dK, hK.size() * 4);
        cudaMalloc(&dV, hV.size() * 4);
        cudaMalloc(&dO, (size_t)Sq * D * 4);
        cudaMemcpy(dQ, hQ.data(), hQ.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dK, hK.data(), hK.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dV, hV.data(), hV.size() * 4, cudaMemcpyHostToDevice);

        for (int causal = 0; causal <= 1; ++causal) {
            // CPU 真值
            std::vector<double> refO((size_t)Sq * D, 0.0);
            for (int i = 0; i < Sq; ++i) {
                std::vector<double> sc(Sk);
                double m = -1e300;
                for (int j = 0; j < Sk; ++j) {
                    if (causal && j > i) { sc[j] = -1e300; continue; }
                    double acc = 0.0;
                    for (int d = 0; d < D; ++d)
                        acc += (double)hQ[(size_t)i * D + d] * hK[(size_t)j * D + d];
                    sc[j] = acc * scale;
                    if (sc[j] > m) m = sc[j];
                }
                double sum = 0.0;
                for (int j = 0; j < Sk; ++j) {
                    sc[j] = (causal && j > i) ? 0.0 : exp(sc[j] - m);
                    sum += sc[j];
                }
                for (int j = 0; j < Sk; ++j) {
                    if (sc[j] == 0.0) continue;
                    const double p = sc[j] / sum;
                    for (int d = 0; d < D; ++d)
                        refO[(size_t)i * D + d] += p * hV[(size_t)j * D + d];
                }
            }

            for (auto& fn : kFns) {
                cudaMemset(dO, 0, (size_t)Sq * D * 4);
                fn.call(dQ, dK, dV, dO, Sq, Sk, D, causal != 0);
                cudaError_t e = cudaDeviceSynchronize();
                std::vector<float> got((size_t)Sq * D);
                cudaMemcpy(got.data(), dO, got.size() * 4, cudaMemcpyDeviceToHost);

                int bad = 0;
                size_t first = 0;
                double worst = 0.0;
                for (size_t idx = 0; idx < got.size(); ++idx) {
                    const double r = refO[idx];
                    const double diff = fabs((double)got[idx] - r);
                    const double tol = 2e-3 + 1e-2 * fabs(r);
                    if (diff > tol) {
                        if (!bad) first = idx;
                        ++bad;
                        worst = std::fmax(worst, diff);
                    }
                }
                const bool ok = (bad == 0) && (e == cudaSuccess);
                if (!ok) ++total_fail;
                std::printf("  Sq=%-4d Sk=%-4d D=%-3d causal=%-2d %-6s %s bad=%-5d first=%-6zu worst=%.2e %s\n",
                            Sq, Sk, D, causal, fn.name, ok ? "PASS" : "FAIL", bad, first, worst,
                            e != cudaSuccess ? cudaGetErrorString(e) : "");
            }
        }
        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    }

    std::printf("\n%s\n\n", total_fail ? "有失败用例" : "全部通过");
    return total_fail ? 1 : 0;
}
