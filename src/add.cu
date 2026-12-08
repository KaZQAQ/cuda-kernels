#include "kernels.h"
#include <algorithm>

// =====================================================================
// D1 任务：写你的第一个 CUDA kernel，让 tests/test_add.cpp 全部 PASS
// 目标不是"跑通"，而是理解三件事：
//   1. 一个 grid 里的线程如何唯一确定自己负责的下标
//   2. 为什么相邻线程访问相邻地址才快（coalescing）
//   3. 越界保护为什么必须写
// =====================================================================

__device__ __forceinline__ float4 add4(const float4& a, const float4& b) {
    float4 c;
    c.x = a.x + b.x;
    c.y = a.y + b.y;
    c.z = a.z + b.z;
    c.w = a.w + b.w;
    return c;
}

__global__ 
void add_kernel(const float*    a, 
                const float*    b, 
                float*          out, 
                int             n
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

__global__ 
void add_kernel_float4( const float4*   a, 
                        const float4*   b, 
                        float4*         out, 
                        int             n
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < n) {
        out[idx] = add4(a[idx], b[idx]);
    }
}

__global__
void add_kernel_tail(const float*   a,
                     const float*   b,
                     float*         out,
                     int tail_begin, int n
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x + tail_begin;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ 
void add_kernel_float4_gs(  const float4*   a, 
                            const float4*   b, 
                            float4*         out, 
                            int             n
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    for(int i = idx;i < n;i +=blockDim.x * gridDim.x) {
        out[i] = add4(a[i], b[i]);
    }
}


void add_naive(const float* a, const float* b, float* out, int n, int block) {
    // TODO(D1): 启动 kernel
    int grid = (n + block - 1) / block;
    add_kernel<<<grid, block>>>(a, b, out, n);
}

//float4 向量化
void add_vec4(const float* a, const float* b, float* out, int n, int block) {

    int nvec = n / 4;
    int tail = n - nvec * 4;              

    if (nvec) {
        int grid = (nvec + block - 1) / block;
        auto _a = reinterpret_cast<const float4*>(a);
        auto _b = reinterpret_cast<const float4*>(b);
        auto _out = reinterpret_cast<float4*>(out);
        add_kernel_float4<<<grid, block>>>(_a, _b, _out, n/4);
    }
    if (tail) {                                     //补尾巴
        add_kernel_tail<<<1, 32>>>(a, b, out, nvec * 4, n);
    }
}

static int sm_count() {
    static const int n = [] {
        int dev = 0;
        cudaGetDevice(&dev);                      
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        return v;
    }();
    return n;
}

//向量化 + grid-stride loop。
// grid == 0 表示由你决定 grid 大小（通常是 SM 数量 × 若干倍）。
void add_vec4_gs(const float* a, const float* b, float* out, int n, int block, int grid) {

    int nvec = n / 4;
    int tail = n - nvec * 4;

    if (nvec) {
        if (grid == 0) {                            //"0 = 自动"
            grid = std::min(sm_count() * 4, (nvec + block - 1) / block);
            grid = std::max(grid, 1);
        }
        add_kernel_float4_gs<<<grid, block>>>(
            reinterpret_cast<const float4*>(a),
            reinterpret_cast<const float4*>(b),
            reinterpret_cast<float4*>(out),
            nvec);
    }
    if (tail) {
        add_kernel_tail<<<1, 32>>>(a, b, out, nvec * 4, n);
    }
}