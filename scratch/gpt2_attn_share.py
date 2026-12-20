import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

import cuda_ops

MODEL = "gpt2"
orig_sdpa = F.scaled_dot_product_attention


def our_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
             scale=None, enable_gqa=False):
    ok = (
        query.is_cuda and query.dtype == torch.float32 and query.dim() == 4
        and query.shape[-1] <= 64 and key.shape[1] == query.shape[1]
        and attn_mask is None and dropout_p == 0.0
        and (scale is None or abs(scale - query.shape[-1] ** -0.5) < 1e-6)
    )
    if ok:
        return cuda_ops.attention(query, key, value, bool(is_causal))
    return orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                     is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)


def bench_with_events(model, ids, impl, label):
    events = []

    def timed(*args, **kwargs):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = impl(*args, **kwargs)
        e.record()
        events.append((s, e))
        return out

    F.scaled_dot_product_attention = timed
    try:
        with torch.inference_mode():
            for _ in range(3):
                model(ids)
            torch.cuda.synchronize()
            events.clear()

            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            model(ids)
            e.record()
            torch.cuda.synchronize()

            total = s.elapsed_time(e)
            attn = sum(a.elapsed_time(b) for a, b in events)
            print(f"{label:6s} total={total:8.3f} ms  attn={attn:8.3f} ms  "
                  f"share={attn / total * 100:5.1f}%  calls={len(events)}")
    finally:
        F.scaled_dot_product_attention = orig_sdpa


def main():
    torch.manual_seed(0)
    model = GPT2LMHeadModel.from_pretrained(MODEL, attn_implementation="sdpa")
    model.eval().cuda()

    for seq in (128, 512, 1024):
        ids = torch.randint(0, 50257, (1, seq), device="cuda")
        print(f"--- seq={seq} ---")
        bench_with_events(model, ids, orig_sdpa, "sdpa")
        bench_with_events(model, ids, our_sdpa, "ours")


if __name__ == "__main__":
    main()