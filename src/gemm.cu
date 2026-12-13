#include "kernels.h"

// =====================================================================
// D4：GEMM   C[M,N] = A[M,K] * B[K,N]
//
// 四个台阶，每一步只加一个复杂度。每步都先 make gemm 过了再往下走。
//
//   step 1  单 block、单 tile、K 不循环      —— 只验证 tile 的索引映射
//   step 2  加 K 方向循环                    —— 正确性完整（= 下面的 gemm_naive）
//   step 3  共享内存 tiling                  —— 第一次真正提速（= gemm_smem）
//   step 4  寄存器 tiling（每线程 4×4）      —— 第二次提速（= gemm_reg）
//
// step 1 的正确性验证方式：临时写一个只有 1 个 block 的 kernel，
// 配一个 32×32×32 的矩阵测，确认 C[0..31][0..31] 对得上。
// 验证完就把那段代码改造成 step 2 的完整版，不要留在仓库里。
// =====================================================================

// ---------------------------------------------------------------------
// v1 · 朴素版（= step 2 的产物）
//
// 每个线程负责 C 的一个元素：
//   col = blockIdx.x * blockDim.x + threadIdx.x   -> C 的列
//   row = blockIdx.y * blockDim.y + threadIdx.y   -> C 的行
//   sum = 0
//   for k in 0..K-1:  sum += A[row*K + k] * B[k*N + col]
//   C[row*N + col] = sum
// ---------------------------------------------------------------------
__global__ 
void gemm_naive_kernel( const float*    A, 
                        const float*    B, 
                        float*          C,
                        int M, int N, int K) {
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int row = blockDim.y * blockIdx.y + threadIdx.y;

    float sum = 0.0f;

    if(col < N && row < M) {
        for(int i=0;i<K;i++)  sum += A[K * row + i] * B[i * N + col];     //A[M][...]:A[N * row + i] * B[...][N]:B[i * N + col] -> C[m][n]:C[row * N + col]

            C[row * N + col] = sum;
    }
}

void gemm_naive(const float*    A, 
                const float*    B, 
                float*          C, 
                int M, int N, int K, 
                int             block) {
    dim3 grid((N + block - 1) / block, (M + block - 1) / block);
    dim3 blk(block, block);
    gemm_naive_kernel<<<grid, blk>>>(A, B, C, M, N, K);
}

// ---------------------------------------------------------------------
// v2 · 共享内存分块（= step 3）
//
// 每个 block 负责 C 的一个 tile × tile 的输出块，K 方向按 tile 分段：
//
//   for k0 in 0, tile, 2*tile, ... < K:
//       把 A 的 tile×tile 块和 B 的 tile×tile 块搬进共享内存 As、Bs
//       __syncthreads()
//       每个线程用自己的 (ty, tx) 在这些 tile 里做内积，累加到寄存器 sum
//       __syncthreads()          // 下一轮要覆盖 As/Bs，必须等所有人用完
//
//   最后把 sum 写回 C（只写一次，而不是每轮都写）
// ---------------------------------------------------------------------
__global__ 
void gemm_smem_kernel(  const float* A, 
                        const float* B, 
                        float* C,
                        int M, int N, int K, 
                        int tile) {

    extern __shared__ float smem[];    // 大小在启动时用 <<<.., .., bytes>>> 传
    const int T = blockDim.x;
    float* As = smem;
    float* Bs = smem + T * T;

    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int row = blockDim.y * blockIdx.y + threadIdx.y;

    int tx = threadIdx.x; int ty = threadIdx.y;

    float sum = 0.0f;

    for(int phase = 0; phase < (K + tile - 1) / tile ;phase++) {
        int mCol = tile * phase + tx;
        if(row < M && mCol < K) As[ty * T + tx] = A[row * K + mCol];
        else As[ty * T + tx] = 0.0f;
        int nRow = tile * phase + ty;
        if(nRow < K && col < N) Bs[ty * T + tx] = B[nRow * N + col];
        else Bs[ty * T + tx] = 0.0f;
        __syncthreads();
        for(int k=0;k < tile;k++) {
            sum += As[ty * T + k] * Bs[k * T + tx];
        }
        __syncthreads();
    }
    if(row < M && col < N) C[row * N + col] = sum;
}

void gemm_smem(const float* A, const float* B, float* C, int M, int N, int K, int tile) {
    // TODO(D4-3)：grid 覆盖 M/tile × N/tile 个输出块
    dim3 grid((N + tile - 1) / tile, (M + tile - 1) / tile);
    dim3 blk(tile, tile);
    gemm_smem_kernel<<<grid, blk, 2 * tile * tile * sizeof(float)>>>(A, B, C, M, N, K, tile);
}

// ---------------------------------------------------------------------
// v3 · 寄存器 tiling（= step 4）
//
// 现在每个线程算 TM×TN = 4×4 = 16 个输出，而不是 1 个。
// 关键收益：读一次 As 的元素，可以用在 4 个输出上；读一次 Bs 同理。
//
// 布局（编译期常量，先别改）：
//   BM = 64, BN = 64, BK = 16
//   TM = 4,  TN = 4
//   每 block 线程数 = (BM/TM) × (BN/TN) = 16 × 16 = 256
//
//   __shared__ float As[BM][BK];     // 可以试 [BK+1] 消冲突
//   __shared__ float Bs[BK][BN];
//   float acc[TM][TN] = {0};
//
//   for k0 in 0..K step BK:
//       装载 As、Bs
//       __syncthreads()
//       for k in 0..BK-1:
//           float a[TM], b[TN];
//           for i in 0..TM-1: a[i] = As[ty*TM + i][k];
//           for j in 0..TN-1: b[j] = Bs[k][tx*TN + j];
//           for i,j: acc[i][j] += a[i] * b[j];
//       __syncthreads()
//
//   把 a[] 和 b[] 先读进寄存器，是这版的核心——
//   直接在内层循环里访问 As/Bs 会让共享内存访问量放大 TM×TN 倍。
// ---------------------------------------------------------------------

constexpr int BM = 64;   // 每个 block 负责 C 的 64 行
constexpr int BN = 64;   // 64 列
constexpr int BK = 16;   // K 方向每次推进 16
constexpr int TM = 4;    // 每线程 4 行
constexpr int TN = 4;    // 每线程 4 列

__global__ void gemm_reg_kernel(const float*    A, 
                                const float*    B, 
                                float*          C,
                                int M, int N, int K) {
    __shared__ float As[BM][BK]; //64 x 16
    __shared__ float Bs[BK][BN]; //16 x 64
    float acc[TM][TN] = {}; 

    int row0 = blockIdx.y * BM;      // C 的行起点
    int col0 = blockIdx.x * BN;      // C 的列起点

    int tid = threadIdx.y * 16 + threadIdx.x;   // 0..255

    for (int k0 = 0; k0 < K; k0 += BK) {
        //As loaded
        for (int e = tid; e < BM * BK; e += blockDim.x * blockDim.y) {
            const int r = e / BK;        // 0..63   → As 的行
            const int c = e % BK;        // 0..15   → As 的列

            const int gr = row0 + r;     // A 的行
            const int gc = k0  + c;      // A 的列（K 方向）

            As[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;
        }
        //Bs loaded
        for (int e = tid; e < BK * BN; e += blockDim.x * blockDim.y) {
            const int r = e / BN;        // 0..15   → Bs 的行（K 方向）
            const int c = e % BN;        // 0..63   → Bs 的列

            const int gr = k0   + r;     // B 的行（K 方向）
            const int gc = col0 + c;     // B 的列（N 方向）

            Bs[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0f;
        }
        __syncthreads();

        for(int k=0;k<BK;k++) {
            float a[TM];
            float b[TN];

            for (int i = 0; i < TM; ++i) a[i] = As[threadIdx.y * TM + i][k];
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][threadIdx.x * TN + j];

             for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) {
            int r = row0 + threadIdx.y * TM + i;
            int c = col0 + threadIdx.x * TN + j;
            if (r < M && c < N) C[r * N + c] = acc[i][j];
        }

}

void gemm_reg(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(BN / TN, BM / TM);                    // (16, 16)
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    gemm_reg_kernel<<<grid, block>>>(A, B, C, M, N, K);
}
