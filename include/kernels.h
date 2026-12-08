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
