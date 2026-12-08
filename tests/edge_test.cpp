// 边界回归测试：覆盖 n % 4 的全部四种余数。
// 为什么必须这样测：只测一个"带尾巴"的尺寸是不够的。
// n = 4194307 的余数是 3，恰好躲过了一个只在余数 1 时发作的 bug。

#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

#include "kernels.h"

struct Fn {
    const char* name;
    void (*call)(const float*, const float*, float*, int, int);
};

static Fn kFns[] = {
    {"add_naive",   add_naive},
    {"add_vec4",    add_vec4},
    {"add_vec4_gs", [](const float* a, const float* b, float* o, int n, int blk) {
                        add_vec4_gs(a, b, o, n, blk, 0);
                    }},
};

// 覆盖余数 0/1/2/3，以及 0、1、2、3 这种比向量宽度还小的极端值
static const int kSizes[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    15, 16, 17, 31, 32, 33, 63, 64, 65,
    1023, 1024, 1025,
    4194307, 4194308
};

int main() {
    int total_fail = 0;

    for (auto& fn : kFns) {
        int fail = 0;
        std::printf("\n[%s]\n", fn.name);
        for (int n : kSizes) {
            std::vector<float> a(n + 1), b(n + 1), h(n + 1, -999.0f);
            for (int i = 0; i < n; ++i) { a[i] = i * 1.0f; b[i] = 2.0f; }

            float *da, *db, *dout;
            cudaMalloc(&da, (size_t)(n + 1) * 4);
            cudaMalloc(&db, (size_t)(n + 1) * 4);
            cudaMalloc(&dout, (size_t)(n + 1) * 4);
            cudaMemcpy(da, a.data(), (size_t)(n + 1) * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(db, b.data(), (size_t)(n + 1) * 4, cudaMemcpyHostToDevice);
            cudaMemset(dout, 0, (size_t)(n + 1) * 4);

            fn.call(da, db, dout, n, 256);
            cudaError_t e = cudaDeviceSynchronize();
            cudaMemcpy(h.data(), dout, (size_t)(n + 1) * 4, cudaMemcpyDeviceToHost);

            int bad = 0, first = -1;
            for (int i = 0; i < n; ++i) {
                if (h[i] != a[i] + b[i]) {
                    if (first < 0) first = i;
                    ++bad;
                }
            }
            if (bad || e != cudaSuccess) {
                ++fail;
                std::printf("  n=%-8d (n%%4=%d)  FAIL  bad=%-3d first_bad=%d %s\n",
                            n, n % 4, bad, first,
                            e != cudaSuccess ? cudaGetErrorString(e) : "");
            }
            cudaFree(da); cudaFree(db); cudaFree(dout);
        }
        if (fail == 0) std::printf("  all %d sizes PASS\n", (int)(sizeof(kSizes) / sizeof(int)));
        total_fail += fail;
    }

    std::printf("\n%s\n\n", total_fail ? "有失败用例" : "全部通过");
    return total_fail ? 1 : 0;
}
