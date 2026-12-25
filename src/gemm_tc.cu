#include "kernels.h"
#include "gemm_tc_variants.h"
#include "tc_utils.h"
#include <cuda_pipeline.h>

// =====================================================================
// D6：Tensor Core GEMM（TF32）
//
// 目标：C[M,N] = A[M,K] * B[K,N]，用 mma.m16n8k8 替代标量 FMA。
//
// 与 D4 的 gemm_reg 相比，最大的变化是：
//   "每个线程算 4x4 个输出"  ->  "32 个线程合作算 16x8 的输出块"
// 线程不再拥有"自己的"输出，而是持有 fragment 规定的几个元素。
//
// ---------------------------------------------------------------------
//   每个 block：128 线程 = 4 个 warp，负责 C 的 64x64
//   4 个 warp 排成 2x2，每个 warp 负责 32x32
//
//   warp_id  = threadIdx.x / 32           (0..3)
//   warp_m   = warp_id / 2                (0..1)
//   warp_n   = warp_id % 2                (0..1)
//
//   每个 warp 的 32x32 = 2 个 m-tile (16) x 4 个 n-tile (8)
//   每个线程的累加器：float acc[2][4][4]
//
//   共享内存：双缓冲，每个 stage 的逻辑形状为 As[64][16]、Bs[16][64]
//   每个 BK=16 分成 2 个 k-slice（每次 8）
// =====================================================================

constexpr int TBM = 64;
constexpr int TBN = 64;
constexpr int TBK = 16;

constexpr int TN_THREADS = 128;                       // 4 warp
constexpr int TNT = TN_THREADS;                       // 别名，方便阅读

template<int StrideA, int StrideB>
__device__ __forceinline__ void load_tile(float (*As)[StrideA], float (*Bs)[StrideB],
                                          const float* A, const float* B,
                                          int row0, int col0, int k0,
                                          int M, int N, int K) {
    const int tx = threadIdx.x;

    // ---- As：64×16 ----
    #pragma unroll
    for (int i = 0; i < (TBM * TBK / 4) / TNT; ++i) {        // 2
        const int e4 = tx + i * TNT;
        const int r  = e4 / (TBK / 4);                        // 0..63
        const int q  = e4 % (TBK / 4);                        // 0..3
        const int gr = row0 + r;
        const int gc = k0 + q * 4;
        if ((K & 3) == 0 && gr < M && gc + 3 < K) {
            __pipeline_memcpy_async(&As[r][q * 4], &A[gr * K + gc], 16);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                As[r][q * 4 + j] = (gr < M && k0 + q * 4 + j < K)
                                   ? A[gr * K + k0 + q * 4 + j] : 0.0f;
        }
    }

    // ---- Bs：16×64 ----
    #pragma unroll
    for (int i = 0; i < (TBK * TBN / 4) / TNT; ++i) {        // 2
        const int e4 = tx + i * TNT;
        const int r  = e4 / (TBN / 4);                        // 0..15
        const int q  = e4 % (TBN / 4);                        // 0..15
        const int gr = k0 + r;
        const int gc = col0 + q * 4;
        if ((N & 3) == 0 && gr < K && gc + 3 < N) {
            __pipeline_memcpy_async(&Bs[r][q * 4], &B[gr * N + gc], 16);
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                Bs[r][q * 4 + j] = (gr < K && col0 + q * 4 + j < N)
                                   ? B[gr * N + col0 + q * 4 + j] : 0.0f;
        }
    }
}

template<bool Grouped, bool Padded>
__global__ void gemm_tc_kernel(const float* A, const float* B, float* C,
                               int M, int N, int K) {
    // ---- 线程身份 ----
    const int lane    = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int warp_m  = warp_id >> 1;     // 0..1
    const int warp_n  = warp_id & 1;      // 0..1
    const int group   = lane >> 2;        // 0..7
    const int tid     = lane & 3;         // 0..3

    // ---- 累加器：2 个 m-tile × 4 个 n-tile × 4 个寄存器 ----
    float acc[2][4][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

    // Multiples of four keep each cp.async destination 16-byte aligned.
    __shared__ __align__(16) float As[2][TBM][TBK + (Padded ? 4 : 0)];
    __shared__ __align__(16) float Bs[2][TBK][TBN + (Padded ? 8 : 0)];

    int row0 = blockIdx.y * TBM;
    int col0 = blockIdx.x * TBN;
    if constexpr (Grouped) {
        // Within each group visit consecutive row tiles for the same B tile.
        // The last group can have fewer rows, including a single tile.
        constexpr int group_rows = 8;
        const int first = (blockIdx.y / group_rows) * group_rows;
        const int rows = min(group_rows, int(gridDim.y) - first);
        const int local = (blockIdx.y - first) * gridDim.x + blockIdx.x;
        row0 = (first + local % rows) * TBM;
        col0 = (local / rows) * TBN;
    }
    load_tile(As[0], Bs[0], A, B, row0, col0, 0, M, N, K);
    __pipeline_commit();

    for (int k0 = 0, step = 0; k0 < K; k0 += TBK, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;

        if (k0 + TBK < K)
            load_tile(As[nxt], Bs[nxt], A, B, row0, col0, k0 + TBK, M, N, K);
        __pipeline_commit();

        __pipeline_wait_prior(1);
        __syncthreads();

        // ---- 计算，全部读 As[cur] / Bs[cur] ----
        for (int ks = 0; ks < TBK; ks += 8) {
            // ① 把这一轮要用的 fragment 全部取进寄存器
            uint32_t a[2][4];
            uint32_t b[4][2];

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int base_r = warp_m * 32 + mt * 16;
                const int ck     = ks + tid;
                a[mt][0] = f2tf32(As[cur][base_r + group    ][ck    ]);
                a[mt][1] = f2tf32(As[cur][base_r + group + 8][ck    ]);
                a[mt][2] = f2tf32(As[cur][base_r + group    ][ck + 4]);
                a[mt][3] = f2tf32(As[cur][base_r + group + 8][ck + 4]);
            }

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int base_c = warp_n * 32 + nt * 8;
                b[nt][0] = f2tf32(Bs[cur][ks + tid    ][base_c + group]);
                b[nt][1] = f2tf32(Bs[cur][ks + tid + 4][base_c + group]);
            }

            // ② 纯计算，不再碰共享内存
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    mma_m16n8k8(acc[mt][nt][0], acc[mt][nt][1],
                                acc[mt][nt][2], acc[mt][nt][3],
                                a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                b[nt][0], b[nt][1]);
        }
        __syncthreads();
    }
    //   3) 写回 C，注意 acc[i][j][0..3] 到 (row, col) 的映射
    for (int mt = 0; mt < 2; ++mt) {
        for (int nt = 0; nt < 4; ++nt) {
            const int r = row0 + warp_m * 32 + mt * 16 + group;
            const int c = col0 + warp_n * 32 + nt * 8 + tid * 2;

            // c0 -> (r, c)      c1 -> (r, c+1)
            // c2 -> (r+8, c)    c3 -> (r+8, c+1)
            if (r < M && c < N)         C[r * N + c]            = acc[mt][nt][0];
            if (r < M && c + 1 < N)     C[r * N + c + 1]        = acc[mt][nt][1];
            if (r + 8 < M && c < N)     C[(r + 8) * N + c]      = acc[mt][nt][2];
            if (r + 8 < M && c + 1 < N) C[(r + 8) * N + c + 1]  = acc[mt][nt][3];
        }
    }
    // 取 fragment 时的下标（以 warp 的 32x32 左下角为原点）：
    //   m-tile mt 的行基址 = warp_m*32 + mt*16
    //   n-tile nt 的列基址 = warp_n*32 + nt*8
    //   k-slice  ks 的列/行偏移 = ks
    //
    //   a0 = As[行基址 + group][ks + tid]
    //   a1 = As[行基址 + group + 8][ks + tid]
    //   a2 = As[行基址 + group][ks + tid + 4]
    //   a3 = As[行基址 + group + 8][ks + tid + 4]
    //
    //   b0 = Bs[ks + tid][列基址 + group]
    //   b1 = Bs[ks + tid + 4][列基址 + group]
    //
    // 写回时（c0..c3 对应 16x8 的四个位置）：
    //   c0 -> (行基址 + group,     列基址 + tid*2)
    //   c1 -> (行基址 + group,     列基址 + tid*2 + 1)
    //   c2 -> (行基址 + group + 8, 列基址 + tid*2)
    //   c3 -> (行基址 + group + 8, 列基址 + tid*2 + 1)
}

TcVariant select_gemm_tc(int M, int N, int K) {
    // Static sm_89 policy calibrated by compare_tc --sweep. No device query
    // or timing on the submission path. Grouping benefits large B panels.
    if (M < 128 || N < 128 || K < 64) return TcVariant::Baseline;
    constexpr long long large_b = 3072LL * 3072;
    if (M >= 8 * TBM && K >= 3072 && 1LL * N * K >= large_b)
        return TcVariant::GroupedPadded;
    return TcVariant::Padded;
}

void gemm_tc_variant(const float* A, const float* B, float* C, int M, int N, int K,
                     TcVariant variant) {
    if (M <= 0 || N <= 0) return;
    if (K == 0) {
        cudaMemsetAsync(C, 0, sizeof(float) * M * N);
        return;
    }
    const dim3 grid(1 + (N - 1) / TBN, 1 + (M - 1) / TBM);
    switch (variant) {
    case TcVariant::Baseline:
        gemm_tc_kernel<false, false><<<grid, TNT>>>(A, B, C, M, N, K);
        break;
    case TcVariant::Padded:
        gemm_tc_kernel<false, true><<<grid, TNT>>>(A, B, C, M, N, K);
        break;
    case TcVariant::Grouped:
        gemm_tc_kernel<true, false><<<grid, TNT>>>(A, B, C, M, N, K);
        break;
    case TcVariant::GroupedPadded:
        gemm_tc_kernel<true, true><<<grid, TNT>>>(A, B, C, M, N, K);
        break;
    }
}

void gemm_tc(const float* A, const float* B, float* C, int M, int N, int K) {
    gemm_tc_variant(A, B, C, M, N, K, select_gemm_tc(M, N, K));
}
