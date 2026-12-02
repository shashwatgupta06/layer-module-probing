"""Exp 03 claim 3/4: which vision location does the trained VLM rely on, per skill? (test-time ablation)

For a trained connector-only VLM (arm probe or control), remove one location's slice of the connector input and
re-score every skill on a fixed test subset (first N questions per skill):
  mean  - replace the slice by its per-channel mean over 256 training images (information removed, scale kept)
  swap  - replace the slice by the same location's features from a different image in the batch (realistic input,
          wrong content)
Rows: none (intact), then every location x {mean, swap}. Output: runs/exp03/vlm/<arm>_connector/ablation.csv

Usage: python src/exp03_ablate.py --arm probe [--n 2000]
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch

from exp03_common import LM_ID, SKILLS, VIT_ID, load_image, load_qa, module_dim, seed_all, vqa_score
from exp03_vlm import Connector, EvalDS, VisionFeats, collate_eval, greedy

R = Path("runs/exp03")


class Ablated:
    """Wraps VisionFeats; optionally replaces location i by its mean or by another image's features."""

    def __init__(self, feats, means):
        self.feats, self.means, self.i, self.mode = feats, means, None, None

    def __call__(self, u8):
        xs = self.feats(u8)
        if self.i is not None:
            x = xs[self.i]
            if self.mode == "mean":
                xs[self.i] = self.means[self.i].to(x.dtype).expand_as(x)
            else:
                xs[self.i] = x.roll(1, dims=0)
        return xs


@torch.no_grad()
def score(lm, conn, feats, tok, dev, sets):
    emb_layer = lm.get_input_embeddings()
    out = {}
    for s, rows in sets.items():
        dl = torch.utils.data.DataLoader(EvalDS(rows, tok), batch_size=32, num_workers=6,  # 64 came within 22 MB of the 16 GB limit
                                         collate_fn=lambda b: collate_eval(b, tok.pad_token_id))
        tot = 0.0
        for u8, ids, att, ii in dl:
            u8, ids, att = u8.to(dev), ids.to(dev), att.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                img = conn(feats(u8))
                x = torch.cat([img.to(torch.bfloat16), emb_layer(ids)], 1)
                a = torch.cat([torch.ones(img.shape[:2], dtype=att.dtype, device=dev), att], 1)
                order = torch.argsort(a, dim=1, stable=True)
                x = torch.gather(x, 1, order[..., None].expand_as(x))
                a = torch.gather(a, 1, order)
                gen = greedy(lm, x, a, 10, tok.eos_token_id)
            for g, i in zip(gen.tolist(), ii.tolist()):
                if tok.eos_token_id in g:
                    g = g[:g.index(tok.eos_token_id)]
                tot += vqa_score(tok.decode(g).split("\n")[0].strip().rstrip("."), rows[i]["answers"])
        out[s] = round(100 * tot / len(rows), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["probe", "control"])
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    seed_all(0)
    dev = "cuda"
    run = R / "vlm" / f"{a.arm}_connector"
    locs = [tuple(x) for x in json.loads((R / "arms.json").read_text())[a.arm]]

    from transformers import AutoModelForCausalLM, AutoTokenizer, SiglipVisionModel
    tok = AutoTokenizer.from_pretrained(LM_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    vit = SiglipVisionModel.from_pretrained(VIT_ID, dtype=torch.bfloat16).to(dev).eval()
    lm = AutoModelForCausalLM.from_pretrained(LM_ID, dtype=torch.bfloat16).to(dev).eval()
    feats = VisionFeats(vit, locs)
    dims = [768 if m == "RC2post" else module_dim(m) for _, m in locs]
    conn = Connector(dims, lm.config.hidden_size).to(dev).eval()
    conn.load_state_dict(torch.load(run / "connector.pt", map_location=dev))

    # per-channel means of each location over 256 training images (mixed skills, seed 0)
    pool = [r for s in SKILLS for r in load_qa(f"{s}_train")]
    imgs = random.Random(0).sample(sorted({r["img"] for r in pool}), 256)
    sums = None
    for i in range(0, 256, 32):
        u8 = torch.stack([load_image(k) for k in imgs[i:i + 32]]).to(dev)
        xs = feats(u8)
        m = [x.float().mean((0, 1)) for x in xs]
        sums = m if sums is None else [s + v for s, v in zip(sums, m)]
    means = [s / 8 for s in sums]
    ab = Ablated(feats, means)

    sets = {s: load_qa(f"{s}_test")[:a.n] for s in SKILLS}
    out = run / "ablation.csv"
    w = csv.writer(open(out, "w", newline=""))
    w.writerow(["ablated", "mode"] + SKILLS)
    t0 = time.time()
    res = score(lm, conn, ab, tok, dev, sets)
    w.writerow(["none", "-"] + [res[s] for s in SKILLS])
    print("intact", res, flush=True)
    for i, (l, m) in enumerate(locs):
        for mode in ["mean", "swap"]:
            ab.i, ab.mode = i, mode
            res = score(lm, conn, ab, tok, dev, sets)
            w.writerow([f"{m}@{l}", mode] + [res[s] for s in SKILLS])
            print(f"{m}@{l} {mode}", res, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    ab.i = None
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
