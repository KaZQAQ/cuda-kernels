import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

import cuda_ops

MODEL = "gpt2"


def bench_ms(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


orig_sdpa = F.scaled_dot_product_attention
stats = {"total": 0, "used": 0}


def patched(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
            scale=None, enable_gqa=False):
    ok = (
        query.is_cuda and query.dtype == torch.float32 and query.dim() == 4
        and query.shape[-1] <= 64
        and key.shape[1] == query.shape[1]          # 暂不支持 GQA
        and attn_mask is None and dropout_p == 0.0
        and (scale is None or abs(scale - query.shape[-1] ** -0.5) < 1e-6)
    )
    stats["total"] += 1
    if ok:
        stats["used"] += 1
        return cuda_ops.attention(query, key, value, bool(is_causal))
    return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                     is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)


def main():
    torch.manual_seed(0)
    model = GPT2LMHeadModel.from_pretrained(MODEL, attn_implementation="sdpa")
    model.eval().cuda()
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M")

    for seq in (128, 512, 1024):
        ids = torch.randint(0, 50257, (1, seq), device="cuda")

        with torch.inference_mode():
            F.scaled_dot_product_attention = orig_sdpa
            t_base = bench_ms(lambda: model(ids))
            ref = model(ids).logits

            stats["total"] = stats["used"] = 0
            F.scaled_dot_product_attention = patched
            t_new = bench_ms(lambda: model(ids))
            logits = model(ids).logits
            F.scaled_dot_product_attention = orig_sdpa

        diff = (logits - ref).abs().max().item()
        print(f"seq={seq:4d}  base={t_base:8.3f} ms  ours={t_new:8.3f} ms  "
              f"speedup={t_base / t_new:5.2f}x  max_logit_diff={diff:.2e}  "
              f"sdpa_calls={stats['used']}/{stats['total']}")


if __name__ == "__main__":
    main()