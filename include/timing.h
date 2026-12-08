#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>

// 用 cudaEvent 计时，返回 warmup 之后的 iters 次运行的中位数（毫秒）。
// 为什么取中位数：偶发的时钟抖动 / 后台进程会污染平均值。
// 为什么必须 warmup：第一次 launch 有 context / 时钟爬升 / cache 冷启动的开销。
inline float median_time_ms(void (*fn)(), int warmup = 20, int iters = 100) {
    // warmup
    for (int i = 0; i < warmup; ++i) fn();
    cudaDeviceSynchronize();

    std::vector<float> samples;
    samples.reserve(iters);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(start, 0);
        fn();
        cudaEventRecord(stop, 0);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        samples.push_back(ms);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

// 便于打印对齐的表格行
inline void print_row(const char* name, double gbs, double pct, bool ok) {
    std::printf("  %-14s %10.1f GB/s   %6.1f%%   %s\n", name, gbs, pct, ok ? "PASS" : "FAIL");
}
