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

// ---------------------------------------------------------------------
// D4：GEMM   C[M,N] = A[M,K] * B[K,N]
//
// 三个矩阵全部 row-major，float，α=1、β=0。
//   A: M × K      B: K × N      C: M × N
//
// 允许任意 M/N/K（包括不是 tile 整数倍的尺寸），越界由 kernel 自己处理。
// ---------------------------------------------------------------------

// v1 · 朴素版：每线程负责 C 的一个元素，K 方向循环直接读全局内存。
//   正确性容易，性能极差（每个输出元素要从显存读 K 个 A 元素和 K 个 B 元素）
//   block = 每边线程数（block×block 线程）
void gemm_naive(const float* A, const float* B, float* C,
                int M, int N, int K, int block = 16);

// v2 · 共享内存分块：每个 block 算一个 tile × tile 的输出块，
//   先在共享内存里把 A、B 的 tile 装好，再在里面做内积。
//   tile 同时作为 BM、BN、BK（默认 32）
void gemm_smem(const float* A, const float* B, float* C,
               int M, int N, int K, int tile = 32);

// v3 · 共享内存 + 寄存器 tiling：每线程算 4×4 个输出，进一步提高复用。
//   分块参数是 gemm.cu 里的编译期常量（BM=64, BN=64, BK=16, TM=TN=4）
void gemm_reg(const float* A, const float* B, float* C, int M, int N, int K);

// ---------------------------------------------------------------------
// D6：Tensor Core (TF32) GEMM
// 语义同 gemm_reg，但内层用 mma.m16n8k8，精度为 TF32（10 位尾数）。
// ---------------------------------------------------------------------
void gemm_tc(const float* A, const float* B, float* C, int M, int N, int K);

// ---------------------------------------------------------------------
// D7：单头 Attention 前向
//   Q: [Sq, D]   K: [Sk, D]   V: [Sk, D]   ->   O: [Sq, D]
//   O[i] = softmax_j( Q[i]·K[j] / sqrt(D) ) · V[j]
//   causal = true 时只允许 j <= i（上三角置 -inf）
// ---------------------------------------------------------------------

// 朴素实现：把 S = QK^T 完整算出来（Sq x Sk），softmax，再乘 V。
// 正确、简单，但需要 O(Sq*Sk) 显存 —— 这是 FlashAttention 要消除的。
void attention_naive(const float* Q, const float* K, const float* V, float* O,
                     int Sq, int Sk, int D, bool causal);

// FlashAttention 前向：不落盘 S，按 K/V 分块 + online softmax。
void attention_flash(const float* Q, const float* K, const float* V, float* O,
                     int Sq, int Sk, int D, bool causal);

void attention_flash_batched(const float* Q, const float* K, const float* V, float* O,
                             int B, int H, int Sq, int Sk, int D, bool causal);
