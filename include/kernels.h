#pragma once
#include <cuda_runtime.h>

// 所有实现都接收 block 大小，方便做参数扫描。
// 如果和你现有实现不一致，改一下函数签名即可（多一个 int 参数）。
void add_naive  (const float* a, const float* b, float* out, int n, int block = 256);

// D2 任务 1：float4 向量化。必须正确处理 n % 4 != 0 的尾巴。
void add_vec4   (const float* a, const float* b, float* out, int n, int block = 256);

// D2 任务 2：向量化 + grid-stride loop。
// grid == 0 表示由你决定 grid 大小（通常是 SM 数量 × 若干倍）。
void add_vec4_gs(const float* a, const float* b, float* out, int n,
                 int block = 256, int grid = 0);

// ---------------------------------------------------------------------
// D3：矩阵转置
//
// in  是 rows × cols 的 row-major 矩阵
// out 是 cols × rows 的 row-major 矩阵
// 语义：out[c * rows + r] = in[r * cols + c]
//
// block = 每个线程块的边长（block × block 线程 = 一个 tile）
//         D3 只测 32 和 16 两种
// ---------------------------------------------------------------------

// 版本 1：每线程一个元素，直接写显存
void transpose_naive(const float* in, float* out, int rows, int cols, int block = 32);

// 版本 2：共享内存 tile，tile 边长 = block，无 padding
void transpose_smem(const float* in, float* out, int rows, int cols, int block = 32);

// 版本 3：同上，但共享内存多一列（padding）
void transpose_smem_pad(const float* in, float* out, int rows, int cols, int block = 32);
