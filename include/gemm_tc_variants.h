#pragma once

// Explicit paths for benchmarking. Normal callers use gemm_tc in kernels.h.
enum class TcVariant { Baseline, Padded, Grouped, GroupedPadded };
TcVariant select_gemm_tc(int M, int N, int K);
void gemm_tc_variant(const float* A, const float* B, float* C, int M, int N, int K,
                     TcVariant variant);
