import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

import cuda_ops


def check(Sq, Sk, D, causal, B=1, H=1):
    torch.manual_seed(0)
    q = torch.randn(B, H, Sq, D, device="cuda", dtype=torch.float32)
    k = torch.randn(B, H, Sk, D, device="cuda", dtype=torch.float32)
    v = torch.randn(B, H, Sk, D, device="cuda", dtype=torch.float32)

    out = cuda_ops.attention(q, k, v, causal)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    diff = (out - ref).abs()
    tol = 2e-3 + 1e-2 * ref.abs()
    bad = int((diff > tol).sum())
    print(f"B={B} H={H} Sq={Sq:4d} Sk={Sk:4d} D={D:2d} causal={int(causal)}  "
          f"max_err={diff.max().item():.3e}  bad={bad}")
    return bad


if __name__ == "__main__":
    total = 0
    cases = [
        (128, 128, 64, False, 1, 1),
        (128, 128, 64, True,  1, 1),
        (200, 150, 64, False, 1, 1),
        (200, 150, 64, True,  1, 1),
        (64, 64, 32, False, 1, 1),
        (1, 1, 4, False, 1, 1),
        (128, 128, 64, False, 2, 4),
    ]
    for c in cases:
        total += check(*c)
    print("PASS" if total == 0 else f"FAIL ({total} bad elements)")