"""Exp 03 stage 1: question-aware attentive probe at every (layer, module) of frozen SigLIP2-B/16-512, per skill.

Why not the paper's linear probe: the four skills are question-dependent (which object to count, which word to read),
so one pooled vector per image cannot answer them. Each probe instead lets the question pick the patches:

  tokens (1024 x D) of one (layer, module) -> 2x2 avg-pool -> 256 x D -> LayerNorm
  question embedding q (frozen SmolLM2-360M, mean of last hidden state)
  4-head attention pooling: keys = W_k x, query = W_q q, values = W_v x -> 512-d
  logits = W_o GELU(pooled + W_p q)   over the skill's top-K training answers

All 96 probes (+1 question-only probe, the no-vision reference) train together on the same batches.
Selection data never touches the VLM test sets: probe train / probe val are disjoint image groups of each skill's
training split.

Usage: python src/exp03_probe.py --skill text [--epochs 4]
Output: runs/exp03/stage1/<skill>/probe_results.csv (layer,module,val_score,...) + log
"""

import argparse
import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp03_common import (LM_ID, MODULES, N_LAYERS, VIT_ID, Capture, load_image, load_qa, module_dim, run_vit,
                          seed_all, to_pixels, vqa_score)

OUT = Path("runs/exp03/stage1")
N_TRAIN, N_VAL, TOPK = 8000, 2000, 1000


def split(rows, seed=0):
    imgs = sorted({r["img"] for r in rows})
    random.Random(seed).shuffle(imgs)
    n_val = min(N_VAL, len(rows) // 5)
    by = {}
    for r in rows:
        by.setdefault(r["img"], []).append(r)
    val, tr = [], []
    for k in imgs:
        (val if len(val) < n_val else tr).extend(by[k])
    rng = random.Random(seed)
    rng.shuffle(tr)
    return tr[:N_TRAIN], val[:n_val]


@torch.no_grad()
def question_embeddings(texts, dev):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LM_ID)
    lm = AutoModelForCausalLM.from_pretrained(LM_ID, torch_dtype=torch.bfloat16).to(dev).eval()
    out = []
    for i in range(0, len(texts), 256):
        b = tok(texts[i:i + 256], return_tensors="pt", padding=True).to(dev)
        h = lm.model(**b).last_hidden_state.float()
        m = b["attention_mask"].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu())
    del lm
    torch.cuda.empty_cache()
    return torch.cat(out)


class Probe(nn.Module):
    def __init__(self, d, dq, k, heads=4, dk=256, dv=512):
        super().__init__()
        self.h = heads
        self.ln = nn.LayerNorm(d) if d else None
        self.wk = nn.Linear(d, dk) if d else None
        self.wv = nn.Linear(d, dv) if d else None
        self.wq = nn.Linear(dq, dk)
        self.wp = nn.Linear(dq, dv)
        self.wo = nn.Linear(dv, k)

    def forward(self, x, q):
        z = self.wp(q)
        if self.ln is not None:
            x = self.ln(x)
            b, n, _ = x.shape
            k = self.wk(x).view(b, n, self.h, -1)
            v = self.wv(x).view(b, n, self.h, -1)
            qq = self.wq(q).view(b, 1, self.h, -1)
            a = ((k * qq).sum(-1) / math.sqrt(k.shape[-1])).softmax(1)  # (b, n, h)
            z = z + (a.unsqueeze(-1) * v).sum(1).reshape(b, -1)
        return self.wo(F.gelu(z))


class DS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return load_image(self.rows[i]["img"]), i


def pool2(x):  # (b, 1024, d) -> (b, 256, d)
    b, n, d = x.shape
    s = int(n ** 0.5)
    return x.view(b, s // 2, 2, s // 2, 2, d).mean((2, 4)).reshape(b, -1, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    seed_all(0)
    dev = "cuda"
    out = OUT / a.skill
    out.mkdir(parents=True, exist_ok=True)

    tr, va = split(load_qa(f"{a.skill}_train"))
    vocab = [w for w, _ in Counter(r["a"] for r in tr).most_common(TOPK)]
    idx = {w: i for i, w in enumerate(vocab)}
    cover = sum(r["a"] in idx for r in tr) / len(tr)
    print(f"skill {a.skill}: train {len(tr)} val {len(va)} classes {len(vocab)} train-target coverage {cover:.3f}",
          flush=True)

    t0 = time.time()
    qe = question_embeddings([r["q"] for r in tr + va], dev)
    qtr, qva = qe[:len(tr)].to(dev), qe[len(tr):].to(dev)
    ytr = torch.tensor([idx.get(r["a"], -100) for r in tr], device=dev)
    print(f"question embeddings {tuple(qe.shape)} in {time.time() - t0:.0f}s", flush=True)

    from transformers import SiglipVisionModel
    vit = SiglipVisionModel.from_pretrained(VIT_ID, torch_dtype=torch.bfloat16).to(dev).eval()
    for p in vit.parameters():
        p.requires_grad_(False)
    locs = [(l, m) for l in range(N_LAYERS) for m in MODULES]
    cap = Capture(vit, set(locs), post=pool2)  # pool at capture time: full grids of 96 locations don't fit
    probes = nn.ModuleDict({f"{l}_{m}": Probe(module_dim(m), qe.shape[1], len(vocab)) for l, m in locs})
    probes["qonly"] = Probe(0, qe.shape[1], len(vocab))
    probes.to(dev)
    opt = torch.optim.AdamW(probes.parameters(), lr=a.lr, weight_decay=0.05)
    dl = torch.utils.data.DataLoader(DS(tr), batch_size=a.bs, shuffle=True, num_workers=6, drop_last=True,
                                     persistent_workers=True)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))

    def evaluate():
        probes.eval()
        preds = {k: [] for k in probes}
        vdl = torch.utils.data.DataLoader(DS(va), batch_size=a.bs, num_workers=6)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for u8, ii in vdl:
                feats = run_vit(vit, to_pixels(u8.to(dev)).bfloat16(), cap)
                q = qva[ii.to(dev)]
                for k, p in probes.items():
                    x = None if k == "qonly" else feats[(int(k.split("_")[0]), k.split("_")[1])]
                    preds[k].append(p(x, q).argmax(-1).cpu())
        probes.train()
        res = {}
        for k, pr in preds.items():
            pr = torch.cat(pr).tolist()
            res[k] = 100 * sum(vqa_score(vocab[c], r["answers"]) for c, r in zip(pr, va)) / len(va)
        return res

    log = open(out / "probe.log", "a")
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        for u8, ii in dl:
            with torch.no_grad():
                feats = run_vit(vit, to_pixels(u8.to(dev, non_blocking=True)).bfloat16(), cap)
            q, y = qtr[ii.to(dev)], ytr[ii.to(dev)]
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for k, p in probes.items():  # one backward per probe: inputs are detached, so graphs never pile up
                x = None if k == "qonly" else feats[(int(k.split("_")[0]), k.split("_")[1])]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lk = F.cross_entropy(p(x, q).float(), y, ignore_index=-100)
                lk.backward()
                loss += lk.item()
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                msg = (f"ep {ep} step {step}/{steps} mean loss {loss / len(probes):.3f} "
                       f"{step * a.bs / (time.time() - t0):.1f} samples/s")
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
        res = evaluate()
        best = max((v, k) for k, v in res.items() if k != "qonly")
        msg = (f"epoch {ep} val: qonly {res['qonly']:.2f} RC2@11 {res['11_RC2']:.2f} best {best[1]} {best[0]:.2f}")
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    with open(out / "probe_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "module", "val_score"])
        for (l, m) in locs:
            w.writerow([l, m, round(res[f"{l}_{m}"], 3)])
        w.writerow([-1, "qonly", round(res["qonly"], 3)])
    meta = {"skill": a.skill, "n_train": len(tr), "n_val": len(va), "classes": len(vocab), "coverage": cover,
            "epochs": a.epochs, "bs": a.bs, "lr": a.lr, "minutes": round((time.time() - t0) / 60, 1),
            "peak_vram_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
