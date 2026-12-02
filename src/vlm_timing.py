"""Stage-0 timing for exp 03: seconds per training step of a nanoVLM-style VLM on this GPU.

SigLIP2-B/16-512 (frozen) -> pixel-shuffle(4) + linear connector -> SmolLM2 (frozen or trained).
Synthetic batch: 512x512 images (64 image tokens after shuffle) + 48 text tokens.
Modes: connector-only (LLM frozen, gradient flows through it) vs connector + full LLM (AdamW).
Connector input: 1 layer (768-d, baseline) or a wide concat (768 + 3072 + 768 = 4608-d, probe-informed example).

Usage: python src/vlm_timing.py --lm HuggingFaceTB/SmolLM2-360M-Instruct
"""

import argparse
import json
import time

import torch
import torch.nn as nn


class Connector(nn.Module):
    def __init__(self, in_dim, out_dim, factor=4):
        super().__init__()
        self.f = factor
        self.proj = nn.Linear(in_dim * factor * factor, out_dim, bias=False)

    def forward(self, x):  # x: (B, 1024, D)
        b, s, d = x.shape
        h = int(s ** 0.5)
        x = x.view(b, h // self.f, self.f, h // self.f, self.f, d).permute(0, 1, 3, 2, 4, 5)
        return self.proj(x.reshape(b, (h // self.f) ** 2, d * self.f * self.f))


def run(lm_id, mode, in_dim, bs, steps=12, warm=3):
    from transformers import AutoModelForCausalLM, SiglipVisionModel

    dev = "cuda"
    vit = SiglipVisionModel.from_pretrained("google/siglip2-base-patch16-512", torch_dtype=torch.bfloat16).to(dev).eval()
    lm = AutoModelForCausalLM.from_pretrained(lm_id, torch_dtype=torch.bfloat16).to(dev)
    lm.gradient_checkpointing_disable()
    for p in vit.parameters():
        p.requires_grad_(False)
    train_lm = mode == "connector+lm"
    for p in lm.parameters():
        p.requires_grad_(train_lm)
    conn = Connector(in_dim, lm.config.hidden_size).to(dev)
    params = list(conn.parameters()) + ([p for p in lm.parameters()] if train_lm else [])
    opt = torch.optim.AdamW(params, lr=1e-4)
    emb = lm.get_input_embeddings()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(steps):
        pix = torch.randn(bs, 3, 512, 512, device=dev, dtype=torch.bfloat16)
        ids = torch.randint(0, 40000, (bs, 48), device=dev)
        t0 = time.time()
        with torch.no_grad():
            hs = vit(pixel_values=pix, output_hidden_states=True).hidden_states
        feats = hs[-1] if in_dim == 768 else torch.cat([hs[6], hs[8].repeat(1, 1, 4), hs[11]], -1)  # 4608-d stand-in
        with torch.autocast("cuda", dtype=torch.bfloat16):
            img = conn(feats.float())
            x = torch.cat([img, emb(ids)], 1)
            labels = torch.cat([torch.full(img.shape[:2], -100, device=dev), ids], 1)
            loss = lm(inputs_embeds=x, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if i >= warm:
            times.append(time.time() - t0)
    r = {"lm": lm_id, "mode": mode, "connector_in": in_dim, "batch": bs,
         "s_per_step": round(sum(times) / len(times), 3),
         "samples_per_s": round(bs * len(times) / sum(times), 1),
         "connector_params_M": round(sum(p.numel() for p in conn.parameters()) / 1e6, 1),
         "peak_vram_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    del vit, lm, conn, opt
    torch.cuda.empty_cache()
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lm", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    p.add_argument("--bs", type=int, default=32)
    a = p.parse_args()
    for mode in ["connector", "connector+lm"]:
        for in_dim in [768, 4608]:
            print(json.dumps(run(a.lm, mode, in_dim, a.bs)), flush=True)
