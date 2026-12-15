#include "kernels.h"
#include <cmath>
#include <cstdio>

// =====================================================================
// D7：单头 Attention 前向
//
//   Q: [Sq, D]   K: [Sk, D]   V: [Sk, D]   ->   O: [Sq, D]
//   O[i] = softmax_j( Q[i]·K[j] / sqrt(D) ) · V[j]
// =====================================================================

// ---------------------------------------------------------------------
// attention_naive：已实现，作为正确性基线和性能对照
//
// 三趟：
//   1) S[i][j] = scale * dot(Q[i], K[j])        （写进全局 S）
//   2) 逐行 softmax（就地）
//   3) O[i][d] = sum_j P[i][j] * V[j][d]
//
// 它的代价就是 S 的显存：Sq × Sk × 4 字节。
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
// attention_flash：你要写的部分
//
// ---------------------------------------------------------------------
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
//   分工建议：
//     - S 有 Br*Bc = 2048 个元素，256 线程 → 每线程算 8 个
//     - O 有 Br*D  = 4096 个元素，每线程 16 个，放寄存器里跨 k0 累加
//     - 行统计（m/l）放共享内存：让 threads 0..Br-1 各管一行做归约，
//       得到的 alpha / P 再让所有线程用
//
// ---------------------------------------------------------------------
//   1. m 初值是 -INFINITY，不是 0；l 初值是 0
//   2. O 在每轮 k0 都要先乘 alpha 再累加 P·V
//   3. causal 时不能只"跳过"被 mask 的位置——要把它们的 P 置 0，
//      否则行和 l 会算进不该算的项
//   4. 最后一步 O /= l（不是 /= l 之前就写回）
//   5. Sq/Sk/D 可能不是 Br/Bc 的倍数：装载、计算、写回都要有边界判断
//   6. alpha = exp(m_old - m_new) ≤ 1，不会溢出；但若 m_new = -inf 会有 NaN（全 mask 的行）
//
//   建议顺序：
//     a) 先 Br=Bc=32、只支持 D=64，跑通 64x64x64 的 causal=false
//     b) 再打开 causal
//     c) 再支持任意 D（动态共享内存 / 模板）
//     d) 最后把 S 的乘法换成 Tensor Core（可选，D8 之后再说）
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

        // ---- 行 softmax：每行 8 个线程（256 线程 = 32 行 × 8）----
        {
            const int r = tid / 8;        // 本线程负责哪一行
            const int lane8 = tid % 8;    // 8 线程内的编号

            float mx = -INFINITY;
            for (int j = lane8; j < BC; j += 8) mx = fmaxf(mx, S[r][j]);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));

            const float m_old = mS[r];
            const float m_new = fmaxf(m_old, mx);
            const float alpha = (m_old == -INFINITY) ? 0.f : expf(m_old - m_new);

            float sum = 0.f;
            for (int j = lane8; j < BC; j += 8) {
                const float p = expf(S[r][j] - m_new);
                S[r][j] = p;
                sum += p;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);

            if (lane8 == 0) {
                lS[r] = lS[r] * alpha + sum;
                mS[r] = m_new;
                alphaS[r] = alpha;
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

void attention_flash(const float* Q, const float* K, const float* V, float* O,
                     int Sq, int Sk, int D, bool causal) {
    const int block = 256;
    const int grid = (Sq + BR - 1) / BR;
    const float scale = 1.0f / sqrtf((float)D);
    attn_flash_kernel<<<grid, block>>>(Q, K, V, O, Sq, Sk, D, scale, causal ? 1 : 0);
}
