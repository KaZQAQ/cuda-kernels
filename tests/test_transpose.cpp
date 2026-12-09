// D3 正确性测试：覆盖方阵、长宽不等、以及小于 tile 边长的极端尺寸。
// 转置的坑集中在"矩形矩阵"和"尺寸不是 tile 整数倍"上，方阵测不出问题。

#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

#include "kernels.h"

struct Fn {
    const char* name;
    void (*call)(const float*, float*, int, int, int);
};

static Fn kFns[] = {
    {"transpose_naive",    transpose_naive},
    {"transpose_smem",     transpose_smem},
    {"transpose_smem_pad", transpose_smem_pad},
};

struct Shape { int rows, cols; };

// 必须全部通过：方阵、窄长、宽扁、非 2 的幂、小于 tile、tile 边界
static const Shape kShapes[] = {
    {4096, 4096},
    {2048, 2048},
    {1024, 768},    // 宽扁
    {768, 1024},    // 窄长
    {1000, 777},    // 非 2 的幂，两个维度都不是 32 的倍数
    {777, 1000},
    {33, 65},
    {65, 33},
    {1, 1},
    {1, 64},
    {64, 1},
    {31, 31},       // 比 tile 小
    {32, 32},       // 恰好一个 tile
    {33, 33},       // 一个 tile + 1
    {128, 64},
};

int main() {
    int total_fail = 0;

    for (auto& fn : kFns) {
        int fail = 0;
        std::printf("\n[%s]\n", fn.name);

        for (auto& s : kShapes) {
            const int rows = s.rows, cols = s.cols;
            const size_t n_in = (size_t)rows * cols;
            const size_t n_out = (size_t)cols * rows;   // 与 n_in 相同，仅语义不同

            std::vector<float> h_in(n_in), h_out(n_out, -1.0f);
            for (size_t i = 0; i < n_in; ++i) h_in[i] = (float)(i % 100000) * 0.001f + 1.0f;

            float *d_in = nullptr, *d_out = nullptr;
            cudaMalloc(&d_in, n_in * sizeof(float));
            cudaMalloc(&d_out, n_out * sizeof(float));
            cudaMemcpy(d_in, h_in.data(), n_in * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemset(d_out, 0, n_out * sizeof(float));

            fn.call(d_in, d_out, rows, cols, 32);
            cudaError_t e = cudaDeviceSynchronize();
            cudaMemcpy(h_out.data(), d_out, n_out * sizeof(float), cudaMemcpyDeviceToHost);

            int bad = 0;
            size_t first_bad = 0;
            bool has_bad = false;
            for (int c = 0; c < cols; ++c) {
                for (int r = 0; r < rows; ++r) {
                    const float want = h_in[(size_t)r * cols + c];
                    const float got = h_out[(size_t)c * rows + r];
                    if (got != want) {
                        if (!has_bad) { first_bad = (size_t)c * rows + r; has_bad = true; }
                        ++bad;
                    }
                }
            }

            if (bad || e != cudaSuccess) {
                ++fail;
                std::printf("  rows=%-5d cols=%-5d  FAIL  bad=%-6d first_bad=%-8zu %s\n",
                            rows, cols, bad, first_bad,
                            e != cudaSuccess ? cudaGetErrorString(e) : "");
            }
            cudaFree(d_in);
            cudaFree(d_out);
        }

        if (fail == 0) {
            std::printf("  all %d shapes PASS\n", (int)(sizeof(kShapes) / sizeof(Shape)));
        }
        total_fail += fail;
    }

    std::printf("\n%s\n\n", total_fail ? "有失败用例" : "全部通过");
    return total_fail ? 1 : 0;
}
