#include "kernels.h"

// =====================================================================
// D3：矩阵转置 —— 建立「共享内存」和「bank conflict」
//
// 输入 in : rows × cols, row-major
// 输出 out: cols × rows, row-major
//   out[c * rows + r] = in[r * cols + c]
//
// 三个版本:
//   1. transpose_naive    —— 每线程一个元素。读是合并的，写是跨行跳跃的 → 极慢
//   2. transpose_smem     —— 32×32 共享内存 tile，两边都能合并访问 → 大幅提升
//   3. transpose_smem_pad —— 只把 smem 多开一列 → 再提升一截（消除 bank conflict）
// =====================================================================

// ---------------------------------------------------------------------
// 版本 1：naive
//
// 每个线程负责 out 的一个元素：
//   c = 块列号（对应 in 的列），r = 块行号（对应 in 的行）
// 读 in[r*cols + c]：同一 warp 内 c 连续 → 合并
// 写 out[c*rows + r]：同一 warp 内地址间隔 rows*4 字节 → 32 次独立事务
// ---------------------------------------------------------------------
__global__ 
void transpose_naive_kernel(const float* in, float* out, int rows, int cols) {
    // TODO(D3-1)
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];
}

// ---------------------------------------------------------------------
// 版本 2：共享内存 tile
//
// 两段，中间一次 __syncthreads()：
//   阶段一：把 in 的一个 32×32 tile 搬进 smem。此时 threadIdx.x 沿 in 的列方向 → 合并读
//   阶段二：从 smem 里"转置着"读出来写 out。让 threadIdx.x 沿 out 的列方向 → 合并写
//
// 关键点：两个阶段里 threadIdx 的含义"换了身份"，
//         smem 就是用来做这个身份交换的缓冲。
// ---------------------------------------------------------------------
__global__ 
void transpose_smem_kernel(const float* in, float* out, int rows, int cols) {
    // TODO(D3-2)
    __shared__ float T[32][32];

    int r = blockIdx.x * blockDim.x + threadIdx.y;
    int c = blockIdx.y * blockDim.y + threadIdx.x;
    if(r < rows && c < cols) T[threadIdx.y][threadIdx.x] = in[r * cols + c];
    __syncthreads(); //block 内部的"集体集合点"：同一个 block 里的所有线程必须全都跑到这一行，才准任何一个往下走。
    int r_ = blockIdx.y * blockDim.y + threadIdx.y;
    int c_ = blockIdx.x * blockDim.x + threadIdx.x;
    if(r_ < cols && c_ < rows) out[r_ * rows + c_] = T[threadIdx.x][threadIdx.y];
}

// ---------------------------------------------------------------------
// 版本 3：padding
//
// 和版本 2 只差一个数字：__shared__ float T[32][33];
//
// 先别改！先：
//   1. 跑 make tbench，记下版本 2 的数字
//   2. 用 ncu 测 bank conflict，记下次数
//   3. 再改成 T[32][33]，重跑，对比两次的 conflict 次数和带宽
// 你要能解释：为什么多开一列就把 32 路冲突拆成了 32 个不同 bank。
// ---------------------------------------------------------------------
__global__ void transpose_smem_pad_kernel(const float* in, float* out, int rows, int cols) {
    // TODO(D3-3)
    //
    __shared__ float T[32][33];

    int r = blockIdx.x * blockDim.x + threadIdx.y;
    int c = blockIdx.y * blockDim.y + threadIdx.x;
    if(r < rows && c < cols) T[threadIdx.y][threadIdx.x] = in[r * cols + c];
    __syncthreads(); //block 内部的"集体集合点"：同一个 block 里的所有线程必须全都跑到这一行，才准任何一个往下走。
    int r_ = blockIdx.y * blockDim.y + threadIdx.y;
    int c_ = blockIdx.x * blockDim.x + threadIdx.x;
    if(r_ < cols && c_ < rows) out[r_ * rows + c_] = T[threadIdx.x][threadIdx.y];
}

// ---------------------------------------------------------------------
// 启动函数：负责算 grid 和 block
// ---------------------------------------------------------------------

void transpose_naive(const float* in, float* out, int rows, int cols, int block) {
    // TODO: 启动 transpose_naive_kernel
    dim3 grid((rows + block - 1) / block, (cols + block - 1) / block);
    dim3 blk(block, block);
    transpose_naive_kernel<<<grid, blk>>>(in, out, rows, cols);
}

void transpose_smem(const float* in, float* out, int rows, int cols, int block) {
    // TODO
    dim3 grid(  (rows + block - 1) / block, 
                (cols + block - 1) / block );
    dim3 blk(block, block);
    transpose_smem_kernel<<<grid,blk>>>(in, out, rows, cols);
}

void transpose_smem_pad(const float* in, float* out, int rows, int cols, int block) {
    // TODO
    dim3 grid(  (rows + block - 1) / block, 
                (cols + block - 1) / block );
    dim3 blk(block, block);
    transpose_smem_pad_kernel<<<grid,blk>>>(in, out, rows, cols);
}
