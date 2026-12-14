#pragma once
#include <cuda_runtime.h>
#include <cstdint>

// =====================================================================
// D6：Tensor Core (TF32) 的样板代码
//
// 一个 warp（32 线程）执行一条 mma.m16n8k8：
//     D(16x8) += A(16x8) * B(8x8)
// A/B 是 TF32，累加器 D 是 FP32。
//
// 线程在 warp 内的编号：
//     lane      = threadIdx.x & 31          (0..31)
//     groupID   = lane >> 2                 (0..7)
//     tid       = lane & 3                  (0..3)
//
// ---------- A 的 fragment：每线程 4 个 ----------
//     a0 : (row = groupID,     col = tid)
//     a1 : (row = groupID + 8, col = tid)
//     a2 : (row = groupID,     col = tid + 4)
//     a3 : (row = groupID + 8, col = tid + 4)
//
// ---------- B 的 fragment：每线程 2 个 ----------
//     b0 : (row = tid,         col = groupID)
//     b1 : (row = tid + 4,     col = groupID)
//
// ---------- C/D 的 fragment：每线程 4 个 ----------
//     c0 : (row = groupID,     col = tid*2)
//     c1 : (row = groupID,     col = tid*2 + 1)
//     c2 : (row = groupID + 8, col = tid*2)
//     c3 : (row = groupID + 8, col = tid*2 + 1)
//
// 记住一点：这是**硬件规定**的，不是可选的优化。
// =====================================================================

// float -> TF32 的 32 位表示（round-to-nearest）
__device__ __forceinline__ uint32_t f2tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

// 一条 mma：c += a * b（c 同时是输入和输出）
__device__ __forceinline__ void mma_m16n8k8(float& c0, float& c1, float& c2, float& c3,
                                            uint32_t a0, uint32_t a1,
                                            uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}
