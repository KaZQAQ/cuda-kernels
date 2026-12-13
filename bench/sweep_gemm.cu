// 参数扫描用的小 bench：只测 gemm_reg，一个尺寸，输出一行结果。
// 用法：./sweep_gemm [n]   （默认 1024）
//
// 注意 warmup 次数：GPU 升频需要时间，warmup 不足会把结果低估 30% 以上。

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <random>
#include <cuda_runtime.h>

#include "kernels.h"
#include "timing.h"

static float *dA = nullptr, *dB = nullptr, *dC = nullptr;
static int gN = 0;
static std::vector<float> hA, hB;

static void run() { gemm_reg(dA, dB, dC, gN, gN, gN); }

int main(int argc, char** argv) {
    const int n = (argc > 1) ? std::atoi(argv[1]) : 1024;
    gN = n;

    cudaSetDevice(0);
    const size_t sz = (size_t)n * n;

    cudaMalloc(&dA, sz * sizeof(float));
    cudaMalloc(&dB, sz * sizeof(float));
    cudaMalloc(&dC, sz * sizeof(float));

    hA.resize(sz);
    hB.resize(sz);
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : hA) v = dist(rng);
    for (auto& v : hB) v = dist(rng);
    cudaMemcpy(dA, hA.data(), sz * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), sz * sizeof(float), cudaMemcpyHostToDevice);

    // 先把 GPU 打热，再开始测量（否则升频过程会被算进计时）
    for (int i = 0; i < 20; ++i) run();
    cudaDeviceSynchronize();

    // 校验 4 个点
    cudaMemset(dC, 0, sz * sizeof(float));
    run();
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("0.0 ERROR\n");
        return 0;
    }
    std::vector<float> got(sz);
    cudaMemcpy(got.data(), dC, sz * sizeof(float), cudaMemcpyDeviceToHost);

    const int pts[4][2] = {{0, 0}, {n / 3, n / 3}, {n / 2, n / 2}, {n - 1, n - 1}};
    bool ok = true;
    for (auto& p : pts) {
        const int i = p[0], j = p[1];
        double acc = 0.0;
        for (int k = 0; k < n; ++k)
            acc += (double)hA[(size_t)i * n + k] * hB[(size_t)k * n + j];
        const float ref = (float)acc;
        if (std::fabs(got[(size_t)i * n + j] - ref) > 1e-3f * std::fmax(1.0f, std::fabs(ref))) {
            ok = false;
            break;
        }
    }

    const float ms = median_time_ms(run, 10, 30);
    const double gflops = 2.0 * (double)n * n * n / (ms * 1e-3) / 1e9;

    std::printf("%.1f %s\n", gflops, ok ? "PASS" : "WRONG");
    return 0;
}
