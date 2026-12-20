import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer

MODEL = "gpt2"

tok = GPT2Tokenizer.from_pretrained(MODEL)
model = GPT2LMHeadModel.from_pretrained(MODEL, attn_implementation="sdpa")
model.eval().cuda()

ids = tok("The quick brown fox", return_tensors="pt").input_ids.cuda()

orig = F.scaled_dot_product_attention
calls = {"n": 0}


def probe(query, key, value, *args, **kwargs):
    calls["n"] += 1
    if calls["n"] <= 2:
        print("call", calls["n"],
              "q:", tuple(query.shape), query.dtype,
              "is_causal:", kwargs.get("is_causal"),
              "attn_mask:", None if kwargs.get("attn_mask") is None else tuple(kwargs["attn_mask"].shape),
              "all_kwargs:", {k: (v if not torch.is_tensor(v) else tuple(v.shape))
                              for k, v in kwargs.items()},
              flush=True)
    return orig(query, key, value, *args, **kwargs)


F.scaled_dot_product_attention = probe

with torch.inference_mode():
    out = model(ids)

print("calls seen:", calls["n"])
print("logits:", tuple(out.logits.shape))