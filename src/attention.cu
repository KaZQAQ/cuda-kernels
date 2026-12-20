#include "kernels.h"
#include <cuda_pipeline.h>
#include "tc_utils.h"
#include <cmath>
#include <cstdio>

// =====================================================================
// D7：单头 Attention 前向
//
//   Q: [Sq, D]   K: [Sk, D]   V: [Sk, D]   ->   O: [Sq, D]
//   O[i] = softmax_j( Q[i]·K[j] / sqrt(D) ) · V[j]
// =====================================================================

// ---------------------------------------------------------------------
// attention_naive作为正确性基线和性能对照
//
// 三趟：
//   1) S[i][j] = scale * dot(Q[i], K[j])        （写进全局 S）
//   2) 逐行 softmax（就地）
//   3) O[i][d] = sum_j P[i][j] * V[j][d]
//
// ---------------------------------------------------------------------

__global__ void attn_score_kernel(const float* Q, const float* K, float* S,
                                  int Sq, int Sk, int D, float scale, int causal) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Sq || j >= Sk) return;
    if (causal && j > i) { S[(size_t)i * Sk + j] = -INFINITY; return; }

    const float* q = Q + (size_t)i * D;
    const float* k = K + (size_t)j * D;
    float acc = 0.0f;
    for (int d = 0; d < D; ++d) acc += q[d] * k[d];
    S[(size_t)i * Sk + j] = acc * scale;
}

// 一行一个 block
__global__ void attn_softmax_kernel(float* S, int Sq, int Sk) {
    const int i = blockIdx.x;
    if (i >= Sq) return;

    float* row = S + (size_t)i * Sk;
    __shared__ float sh[256];

    float m = -INFINITY;
    for (int j = threadIdx.x; j < Sk; j += blockDim.x) m = fmaxf(m, row[j]);
    sh[threadIdx.x] = m;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    m = sh[0];
    if (m == -INFINITY) m = 0.0f;      // 整行都被 mask（理论上 Sq<=Sk 的 causal 才会遇到）

    float sum = 0.0f;
    for (int j = threadIdx.x; j < Sk; j += blockDim.x) {
        float v = expf(row[j] - m);
        row[j] = v;
        sum += v;
    }
    sh[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    sum = sh[0];
    for (int j = threadIdx.x; j < Sk; j += blockDim.x) row[j] /= sum;
}

__global__ void attn_apply_kernel(const float* P, const float* V, float* O,
                                  int Sq, int Sk, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Sq || d >= D) return;

    const float* p = P + (size_t)i * Sk;
    float acc = 0.0f;
    for (int j = 0; j < Sk; ++j) acc += p[j] * V[(size_t)j * D + d];
    O[(size_t)i * D + d] = acc;
}

// 工作区：Sq × Sk 的 float。用 static 缓存，避免计时里反复 cudaMalloc。
static float* g_attn_ws = nullptr;
static size_t g_attn_ws_cap = 0;

void attention_naive(const float* Q, const float* K, const float* V, float* O,
                     int Sq, int Sk, int D, bool causal) {
    const size_t need = (size_t)Sq * Sk;
    if (need > g_attn_ws_cap) {
        if (g_attn_ws) cudaFree(g_attn_ws);
        cudaMalloc(&g_attn_ws, need * sizeof(float));
        g_attn_ws_cap = need;
    }

    const float scale = 1.0f / sqrtf((float)D);

    dim3 bs(16, 16);
    dim3 gs((Sk + 15) / 16, (Sq + 15) / 16);
    attn_score_kernel<<<gs, bs>>>(Q, K, g_attn_ws, Sq, Sk, D, scale, causal ? 1 : 0);

    attn_softmax_kernel<<<Sq, 256>>>(g_attn_ws, Sq, Sk);

    dim3 ba(16, 16);
    dim3 ga((D + 15) / 16, (Sq + 15) / 16);
    attn_apply_kernel<<<ga, ba>>>(g_attn_ws, V, O, Sq, Sk, D);
}

// =====================================================================
// --------------------------------------------------------------------
// 思路（online softmax，按 K/V 分块，S 不落显存）
//
//   每个 block 负责 Br 行 query：
//     把 Q 的 [Br, D] 搬进共享内存
//     初始化  m[Br] = -inf,  l[Br] = 0,  O[Br][D] = 0
//
//     for k0 = 0, Bc, 2*Bc, ... < Sk:
//       把 K 的 [Bc, D]、V 的 [Bc, D] 搬进共享内存
//       算 S_block[Br][Bc] = Q · K^T * scale        （注意是转置：K 的行是 key）
//       若 causal，把 j > i 的 score 置 -inf
//
//       逐行做 online softmax 更新（对每行 i）：
//           m_new = max(m_old, rowmax(S_block))
//           alpha = exp(m_old - m_new)
//           P     = exp(S_block - m_new)
//           l_new = l_old * alpha + rowsum(P)
//           O[i]  = O[i] * alpha + P · V_block
//           m = m_new, l = l_new
//
//     最后 O[i] /= l[i]
//
// ---------------------------------------------------------------------
// 一个可用的映射（D=64 时）
//
//   Br = 64（query 行/block），Bc = 32（key 列/step），线程 = 256
//   共享内存（动态，约 40 KB）：
//       Qs[Br][D]   64*64*4 = 16 KB
//       Ks[Bc][D]   32*64*4 =  8 KB
//       Vs[Bc][D]   32*64*4 =  8 KB
//       S [Br][Bc]  64*32*4 =  8 KB
//       m[Br], l[Br] 各 64 个 float
//
// ---------------------------------------------------------------------

constexpr int BR        = 32;      // 每个 block 管 32 行 query
constexpr int BC        = 32;      // 每次处理 32 个 key
constexpr int MAXD      = 64;
constexpr int THREADS   = 256;
constexpr int ACC_MAX   = (BR * MAXD) / THREADS;   // 8：每线程最多持有的 O 元素数

__global__ void attn_flash_kernel(  const float* Q, 
                                    const float* K, 
                                    const float* V,
                                    float* O, int Sq, int Sk, 
                                    int D, float scale, int causal) {
    __shared__ float Qs[BR][MAXD + 1]; // Q
    __shared__ float Ks[BC][MAXD + 1]; // K 块
    __shared__ float Vs[BC][MAXD + 1]; // V 块
    __shared__ float S [BR][BC   + 1];   // 每行多一列，消 softmax 的 bank conflict
    __shared__ float mS[BR], lS[BR], alphaS[BR];

    const int bh = blockIdx.y;
    Q += (size_t)bh * (size_t)Sq * D;
    K += (size_t)bh * (size_t)Sk * D;
    V += (size_t)bh * (size_t)Sk * D;
    O += (size_t)bh * (size_t)Sq * D;

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x * BR;

    // ---- 装载 Q ----
    for (int e = tid; e < BR * D; e += THREADS) {
        const int r = e / D, c = e % D;
        const int gi = row0 + r;
        Qs[r][c] = (gi < Sq) ? Q[(size_t)gi * D + c] : 0.f;
    }
    if (tid < BR) { mS[tid] = -INFINITY; lS[tid] = 0.f; }
    __syncthreads();                       // Qs / mS / lS 对后续所有线程可见

    float acc[ACC_MAX];
    #pragma unroll
    for (int k = 0; k < ACC_MAX; ++k) acc[k] = 0.0f;

    for (int k0 = 0; k0 < Sk; k0 += BC) {
        // causal：整块 key 都在所有 query 行之后，后面也不可能再有有效的
        if (causal && k0 > row0 + BR - 1) break;

        // ---- 装载 K/V 块 ----
        for (int e = tid; e < BC * D; e += THREADS) {
            const int r = e / D, c = e % D, j = k0 + r;
            if (j < Sk) {
                Ks[r][c] = K[(size_t)j * D + c];
                Vs[r][c] = V[(size_t)j * D + c];
            } else {
                Ks[r][c] = 0.0f;
                Vs[r][c] = 0.0f;
            }
        }
        __syncthreads();

        // ---- S = Qs · Ksᵀ × scale ----
        for (int e = tid; e < BR * BC; e += THREADS) {
            const int r = e / BC, j = e % BC;
            float s = 0.0f;
            for (int d = 0; d < D; ++d) s += Qs[r][d] * Ks[j][d];
            s *= scale;
            const int gi = row0 + r, gj = k0 + j;
            if (gj >= Sk) s = -INFINITY;
            if (causal && gj > gi) s = -INFINITY;
            S[r][j] = s;
        }
        __syncthreads();

        // ---- 行 softmax：一个 warp 协作处理一行 ----
        {
            const int warpId = tid >> 5;                       // 0..7
            const int lane   = tid & 31;                       // 0..31
            constexpr int WARPS = THREADS / 32;                // 8
            constexpr int ROWS_PER_WARP = BR / WARPS;          // 4

            #pragma unroll
            for (int ri = 0; ri < ROWS_PER_WARP; ++ri) {
                const int r = warpId * ROWS_PER_WARP + ri;

                // 1) 本行最大值（lane 各负责 j = lane, lane+32, ...）
                float mx = -INFINITY;
                for (int j = lane; j < BC; j += 32) mx = fmaxf(mx, S[r][j]);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

                const float m_old = mS[r];
                const float m_new = fmaxf(m_old, mx);
                const float alpha = (m_old == -INFINITY) ? 0.f : expf(m_old - m_new);

                // 2) exp 并写回 P
                float sum = 0.f;
                for (int j = lane; j < BC; j += 32) {
                    const float p = expf(S[r][j] - m_new);
                    S[r][j] = p;
                    sum += p;
                }
                // 3) 求和（warp 归约）
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sum += __shfl_xor_sync(0xffffffffu, sum, off);

                // 4) 只让 lane 0 更新共享状态
                if (lane == 0) {
                    lS[r] = lS[r] * alpha + sum;
                    mS[r] = m_new;
                    alphaS[r] = alpha;
                }
            }
        }
        __syncthreads();

        // ---- O 更新 ----
        // THREADS 是 D 的倍数时（测试里 D ∈ {4,8,16,32,64}），
        // d = tid % D 在各 k 之间不变 → j 放外层，Vs[j][d] 只读一次
        if (THREADS % D == 0) {
            const int d0 = tid % D;
            const int r_base = tid / D;
            const int r_step = THREADS / D;

            #pragma unroll
            for (int k = 0; k < ACC_MAX; ++k) {
                const int e = tid + k * THREADS;
                if (e >= BR * D) break;
                acc[k] *= alphaS[r_base + k * r_step];
            }
            for (int j = 0; j < BC; ++j) {
                const float v = Vs[j][d0];
                #pragma unroll
                for (int k = 0; k < ACC_MAX; ++k) {
                    const int e = tid + k * THREADS;
                    if (e >= BR * D) break;
                    acc[k] += S[r_base + k * r_step][j] * v;
                }
            }
        } else {
            for (int k = 0; k < ACC_MAX; ++k) {
                const int e = tid + k * THREADS;
                if (e >= BR * D) break;
                const int r = e / D, d = e % D;
                float o = acc[k] * alphaS[r];
                for (int j = 0; j < BC; ++j) o += S[r][j] * Vs[j][d];
                acc[k] = o;
            }
        }
        __syncthreads();
    }

    // ---- 写回 ----
    for (int k = 0; k < ACC_MAX; ++k) {
        const int e = tid + k * THREADS;
        if (e >= BR * D) break;
        const int r = e / D, d = e % D, gi = row0 + r;
        if (gi < Sq) O[(size_t)gi * D + d] = acc[k] / lS[r];
    }
}

// =====================================================================
// D7-B：Tensor Core 版 FlashAttention（D=64 专用，其他 D 回退到标量版）
//
// 一个 block = 128 线程 = 4 warp，负责 BR=64 行 query。
// 每个 k-block 处理 BC=32 个 key。
//
//   S(64x32)  = Q(64x64) · K(32x64)^T     —— 用 mma.m16n8k8
//   P         = softmax(S)（逐行，沿用标量版）
//   O(64x64) += P(64x32) · V(32x64)       —— 用 mma.m16n8k8
//
// warp 排布 2x2：
//   warp_id = tid/32; wm = warp_id>>1; wn = warp_id&1
//   S：每个 warp 负责 32x16
//   O：每个 warp 负责 32x32
// =====================================================================

constexpr int T_BR = 32;
constexpr int T_BC = 16;
constexpr int T_D  = 64;

__global__ void attn_flash_tc_kernel(const float* Q, const float* K, const float* V,
                                     float* O, int Sq, int Sk, float scale, int causal) {
    __shared__ float Qs[T_BR][T_D + 4];
    __shared__ __align__(16) float Ks[2][T_BC][T_D + 4];
    __shared__ __align__(16) float Vs[2][T_BC][T_D + 4];
    __shared__ float S [T_BR][T_BC + 4];
    __shared__ float mS[T_BR], lS[T_BR], alphaS[T_BR];

    const int bh = blockIdx.y;
    Q += (size_t)bh * (size_t)Sq * T_D;
    K += (size_t)bh * (size_t)Sk * T_D;
    V += (size_t)bh * (size_t)Sk * T_D;
    O += (size_t)bh * (size_t)Sq * T_D;

    const int tid = threadIdx.x;          // 0..127
    const int warp = tid >> 5;            // 0..3
    const int lane = tid & 31;
    const int wm = warp >> 1;             // 0..1
    const int wn = warp & 1;              // 0..1
    const int group = lane >> 2;          // 0..7
    const int tl = lane & 3;              // 0..3
    const int row0 = blockIdx.x * T_BR;

    // ---- 装载 Q ----
    for (int e = tid; e < T_BR * T_D; e += 128) {
        int r = e / T_D, c = e % T_D;
        int gi = row0 + r;
        Qs[r][c] = (gi < Sq) ? Q[(size_t)gi * T_D + c] : 0.0f;
    }
    if (tid < T_BR) { mS[tid] = -INFINITY; lS[tid] = 0.0f; }

    // ---- O 的累加器：2 个 m-tile × 4 个 n-tile × 4 ----
    float o_acc[1][4][4];
    for (int mt = 0; mt < 1; ++mt)
        for (int nt = 0; nt < 4; ++nt)
            for (int c = 0; c < 4; ++c) o_acc[mt][nt][c] = 0.0f;

    // ---- cp.async 预取：把一块 K/V 异步搬进指定缓冲区 ----
    constexpr int KV_CHUNKS = T_BC * (T_D / 4);      // 32*16 = 512 个 16B 块
    auto prefetch_kv = [&](int buf, int kk0) {
        for (int e = tid; e < KV_CHUNKS; e += 128) {
            const int r = e / (T_D / 4);
            const int q = e % (T_D / 4);
            const int j = kk0 + r;
            if (j < Sk) {
                __pipeline_memcpy_async(&Ks[buf][r][q * 4], &K[(size_t)j * T_D + q * 4], 16);
                __pipeline_memcpy_async(&Vs[buf][r][q * 4], &V[(size_t)j * T_D + q * 4], 16);
            } else {
                for (int t = 0; t < 4; ++t) { Ks[buf][r][q * 4 + t] = 0.0f; Vs[buf][r][q * 4 + t] = 0.0f; }
            }
        }
    };

    // causal：只需要扫到「本 block 最靠后 query 行」对应的 key
    const int k_end = causal ? min(Sk, row0 + T_BR) : Sk;

    prefetch_kv(0, 0);
    __pipeline_commit();

    for (int k0 = 0, step = 0; k0 < k_end; k0 += T_BC, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;

        // 预取下一块（与当前块的计算重叠）
        if (k0 + T_BC < k_end) prefetch_kv(nxt, k0 + T_BC);
        __pipeline_commit();
        __pipeline_wait_prior(1);
        __syncthreads();

        // ---- S = Q K^T ----
        float s_acc[1][T_BC / 16][4];
        for (int mt = 0; mt < 1; ++mt)
            for (int nt = 0; nt < (T_BC / 16); ++nt)
                for (int c = 0; c < 4; ++c) s_acc[mt][nt][c] = 0.0f;

        for (int kk = 0; kk < T_D; kk += 8) {
            uint32_t af[1][4];
            for (int mt = 0; mt < 1; ++mt) {
                const int br = wm * 16;
                af[mt][0] = f2tf32(Qs[br + group    ][kk + tl]);
                af[mt][1] = f2tf32(Qs[br + group + 8][kk + tl]);
                af[mt][2] = f2tf32(Qs[br + group    ][kk + tl + 4]);
                af[mt][3] = f2tf32(Qs[br + group + 8][kk + tl + 4]);
            }
            for (int nt = 0; nt < (T_BC / 16); ++nt) {
                const int bc = wn * (T_BC / 2) + nt * 8;
                const uint32_t b0 = f2tf32(Ks[cur][bc + group][kk + tl]);
                const uint32_t b1 = f2tf32(Ks[cur][bc + group][kk + tl + 4]);
                for (int mt = 0; mt < 1; ++mt) {
                    mma_m16n8k8(s_acc[mt][nt][0], s_acc[mt][nt][1],
                                s_acc[mt][nt][2], s_acc[mt][nt][3],
                                af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1);
                }
            }
        }

        // ---- 写 S：缩放 + mask ----
        for (int mt = 0; mt < 1; ++mt) {
            const int br = wm * 16;
            for (int nt = 0; nt < (T_BC / 16); ++nt) {
                const int bc = wn * (T_BC / 2) + nt * 8;
                const int r_hi = br + group, r_lo = br + group + 8;
                const int c0 = bc + tl * 2, c1 = c0 + 1;

                float v0 = s_acc[mt][nt][0] * scale;
                float v1 = s_acc[mt][nt][1] * scale;
                float v2 = s_acc[mt][nt][2] * scale;
                float v3 = s_acc[mt][nt][3] * scale;

                const int gi_hi = row0 + r_hi, gi_lo = row0 + r_lo;
                const int gj0 = k0 + c0, gj1 = k0 + c1;

                if (gj0 >= Sk || (causal && gj0 > gi_hi)) v0 = -INFINITY;
                if (gj1 >= Sk || (causal && gj1 > gi_hi)) v1 = -INFINITY;
                if (gj0 >= Sk || (causal && gj0 > gi_lo)) v2 = -INFINITY;
                if (gj1 >= Sk || (causal && gj1 > gi_lo)) v3 = -INFINITY;

                S[r_hi][c0] = v0; S[r_hi][c1] = v1;
                S[r_lo][c0] = v2; S[r_lo][c1] = v3;
            }
        }
        __syncthreads();

        // ---- 行 softmax（前 64 个线程，每线程一行） ----
        if (tid < T_BR) {
            const int r = tid;
            float mx = -INFINITY;
            for (int j = 0; j < T_BC; ++j) mx = fmaxf(mx, S[r][j]);
            const float m_old = mS[r];
            const float m_new = fmaxf(m_old, mx);
            const float alpha = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
            float sum = 0.0f;
            for (int j = 0; j < T_BC; ++j) {
                float p = expf(S[r][j] - m_new);
                S[r][j] = p;
                sum += p;
            }
            lS[r] = lS[r] * alpha + sum;
            mS[r] = m_new;
            alphaS[r] = alpha;
        }
        __syncthreads();

        // ---- O 先乘 alpha ----
        for (int mt = 0; mt < 1; ++mt) {
            const int br = wm * 16;
            const float a_hi = alphaS[br + group];
            const float a_lo = alphaS[br + group + 8];
            for (int nt = 0; nt < 4; ++nt) {
                o_acc[mt][nt][0] *= a_hi; o_acc[mt][nt][1] *= a_hi;
                o_acc[mt][nt][2] *= a_lo; o_acc[mt][nt][3] *= a_lo;
            }
        }

        // ---- O += P V（K 方向 = BC=32，4 个 k-slice） ----
        for (int kk = 0; kk < T_BC; kk += 8) {
            uint32_t af[1][4];
            for (int mt = 0; mt < 1; ++mt) {
                const int br = wm * 16;
                af[mt][0] = f2tf32(S[br + group    ][kk + tl]);
                af[mt][1] = f2tf32(S[br + group + 8][kk + tl]);
                af[mt][2] = f2tf32(S[br + group    ][kk + tl + 4]);
                af[mt][3] = f2tf32(S[br + group + 8][kk + tl + 4]);
            }
            for (int nt = 0; nt < 4; ++nt) {
                const int dd = wn * 32 + nt * 8;
                const uint32_t b0 = f2tf32(Vs[cur][kk + tl    ][dd + group]);
                const uint32_t b1 = f2tf32(Vs[cur][kk + tl + 4][dd + group]);
                for (int mt = 0; mt < 1; ++mt) {
                    mma_m16n8k8(o_acc[mt][nt][0], o_acc[mt][nt][1],
                                o_acc[mt][nt][2], o_acc[mt][nt][3],
                                af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // ---- 写回 O / l ----
    for (int mt = 0; mt < 1; ++mt) {
        const int br = wm * 16;
        const int r_hi = br + group, r_lo = br + group + 8;
        const int gi_hi = row0 + r_hi, gi_lo = row0 + r_lo;
        for (int nt = 0; nt < 4; ++nt) {
            const int dd = wn * 32 + nt * 8 + tl * 2;
            if (gi_hi < Sq) {
                O[(size_t)gi_hi * T_D + dd    ] = o_acc[mt][nt][0] / lS[r_hi];
                O[(size_t)gi_hi * T_D + dd + 1] = o_acc[mt][nt][1] / lS[r_hi];
            }
            if (gi_lo < Sq) {
                O[(size_t)gi_lo * T_D + dd    ] = o_acc[mt][nt][2] / lS[r_lo];
                O[(size_t)gi_lo * T_D + dd + 1] = o_acc[mt][nt][3] / lS[r_lo];
            }
        }
    }
}

void attention_flash(const float* Q, const float* K, const float* V, float* O,
                     int Sq, int Sk, int D, bool causal) {
    const float scale = 1.0f / sqrtf((float)D);
    if (D == 64) {
        const int block = 128;
        const int grid = (Sq + T_BR - 1) / T_BR;
        attn_flash_tc_kernel<<<grid, block>>>(Q, K, V, O, Sq, Sk, scale, causal ? 1 : 0);
    } else {
        const int block = 256;
        const int grid = (Sq + BR - 1) / BR;
        attn_flash_kernel<<<grid, block>>>(Q, K, V, O, Sq, Sk, D, scale, causal ? 1 : 0);
    }
}

void attention_flash_batched(const float* Q, const float* K, const float* V, float* O,
                             int B, int H, int Sq, int Sk, int D, bool causal) {
    const float scale = 1.0f / sqrtf((float)D);
    const int heads = B * H;
    if (D == 64) {
        const int block = 128;
        dim3 grid((Sq + T_BR - 1) / T_BR, heads);
        attn_flash_tc_kernel<<<grid, block>>>(Q, K, V, O, Sq, Sk, scale, causal ? 1 : 0);
    } else {
        const int block = 256;
        dim3 grid((Sq + BR - 1) / BR, heads);
        attn_flash_kernel<<<grid, block>>>(Q, K, V, O, Sq, Sk, D, scale, causal ? 1 : 0);
    }
}