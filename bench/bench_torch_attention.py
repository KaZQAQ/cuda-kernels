"""Benchmark cuda_ops.attention against PyTorch SDPA (fp32).

Usage:
    source ~/venvs/torch/bin/activate
    cd /gpu-learning/project/cuda_vector_add
    python bench/bench_torch_attention.py
"""
import os
import sys
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

import cuda_ops


def bench_ms(fn, warmup=10, iters=50, repeats=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / iters)
    return median(samples)


def main():
    torch.manual_seed(0)
    B, H, D = 1, 8, 64

    print(f"torch {torch.__version__} | cuda {torch.version.cuda} | {torch.cuda.get_device_name(0)}")
    print(f"B={B} H={H} D={D} dtype=float32\n")
    print(f"{'n':>5} {'causal':>7} {'sdpa(ms)':>9} {'ours(ms)':>9} {'speedup':>8} {'ours TFLOPS':>12}")

    for n in (512, 1024, 2048, 4096):
        for causal in (False, True):
            q = torch.randn(B, H, n, D, device="cuda", dtype=torch.float32)
            k = torch.randn(B, H, n, D, device="cuda", dtype=torch.float32)
            v = torch.randn(B, H, n, D, device="cuda", dtype=torch.float32)

            t_sdpa = bench_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal))
            t_ours = bench_ms(lambda: cuda_ops.attention(q, k, v, causal))

            flops = 4.0 * B * H * n * n * D
            tflops = flops / (t_ours * 1e-3) / 1e12
            print(f"{n:5d} {str(causal):>7} {t_sdpa:9.3f} {t_ours:9.3f} {t_sdpa / t_ours:7.2f}x {tflops:12.2f}")


if __name__ == "__main__":
    main()
