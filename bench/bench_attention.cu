// D7 性能对比：naive（落盘 S） vs FlashAttention（不落盘）
// 用法：./bench_attention [verify]

#include <cstdio>
#include <vector>
#include <cmath>
#include <random>
#include <cuda_runtime.h>

#include "kernels.h"
#include "timing.h"

static float *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dO = nullptr;
static int gSq = 0, gSk = 0, gD = 0;
static bool gCausal = false;

static void run_naive() { attention_naive(dQ, dK, dV, dO, gSq, gSk, gD, gCausal); }
static void run_flash() { attention_flash(dQ, dK, dV, dO, gSq, gSk, gD, gCausal); }

int main(int argc, char** argv) {
    const bool doVerify = (argc > 1 && argv[1][0] == 'v');
    cudaSetDevice(0);

    const int sizes[] = {128, 256, 512, 1024, 2048};
    const int D = 64;
    const bool causal = false;

    std::printf("\nAttention 前向对比（head_dim=%d, causal=%d）\n", D, causal);
    std::printf("  %-6s %-6s %10s %10s %10s %10s\n",
                "Sq", "Sk", "naive ms", "flash ms", "naive GF/s", "flash GF/s");

    for (int n : sizes) {
        gSq = gSk = n;
        gD = D;
        gCausal = causal;

        const size_t sz = (size_t)n * D;
        cudaMalloc(&dQ, sz * 4); cudaMalloc(&dK, sz * 4);
        cudaMalloc(&dV, sz * 4); cudaMalloc(&dO, sz * 4);

        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> h(sz);
        for (auto& v : h) v = dist(rng);
        cudaMemcpy(dQ, h.data(), sz * 4, cudaMemcpyHostToDevice);
        for (auto& v : h) v = dist(rng);
        cudaMemcpy(dK, h.data(), sz * 4, cudaMemcpyHostToDevice);
        for (auto& v : h) v = dist(rng);
        cudaMemcpy(dV, h.data(), sz * 4, cudaMemcpyHostToDevice);

        const double flops = 4.0 * (double)n * n * D;

        const int iters = (n <= 256) ? 20 : (n <= 512 ? 10 : (n <= 1024 ? 5 : 3));

        float msN = median_time_ms(run_naive, 2, iters);
        float msF = median_time_ms(run_flash, 2, iters);

        std::printf("  %-6d %-6d %10.3f %10.3f %10.1f %10.1f\n",
                    n, n, msN, msF,
                    flops / (msN * 1e-3) / 1e9,
                    flops / (msF * 1e-3) / 1e9);

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    }

    std::printf("\n注意：naive 还需要额外 %s 显存的 S 矩阵\n\n",
                doVerify ? "(见上表)" : "Sq*Sk*4 字节");
    return 0;
}
