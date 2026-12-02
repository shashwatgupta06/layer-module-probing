"""Exp 03 stage 2: train a nanoVLM-style VLM on the skill mix, then score each skill.

Model: SigLIP2-B/16-512 (frozen) -> chosen (layer, module) token grids, each through its own LayerNorm, concatenated
on channels -> pixel shuffle 4 -> one linear (no bias) -> 64 image tokens -> SmolLM2-360M-Instruct.
The arms differ only in which locations feed the connector (runs/exp03/arms.json, from exp03_select.py):
  normal = last block + SigLIP final LN (what nanoVLM uses); probe = per-skill probe picks; control = the last block
  plus the same modules at random unused layers. Modes: connector (LLM frozen; used here) or full (connector + LLM).

Data: 40k samples per skill in SKILLS (exp03_common; final mix from runs/exp03/skills.json), cycled/subsampled with
seed 0, mixed and shuffled, same order for every arm. Loss on answer tokens only.
Scoring: greedy decoding (<= 10 tokens) on each skill's test set; VQA accuracy where several reference answers exist,
exact match otherwise.

Usage: python src/exp03_vlm.py --arm normal --mode connector [--eval_only]
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from exp03_common import (LM_ID, SKILLS, VIT_ID, Capture, load_image, load_qa, module_dim, run_vit, seed_all,
                          to_pixels, vqa_score)

R = Path("runs/exp03")
PER_SKILL = 40_000
PROMPT = "Question: {q}\nAnswer briefly.\nAnswer:"
EVAL_BS = 64


class Connector(nn.Module):
    def __init__(self, dims, out_dim, factor=4):
        super().__init__()
        self.f = factor
        self.lns = nn.ModuleList(nn.LayerNorm(d) for d in dims)
        self.proj = nn.Linear(sum(dims) * factor * factor, out_dim, bias=False)

    def forward(self, xs):  # list of (B, 1024, d)
        x = torch.cat([ln(x.float()) for ln, x in zip(self.lns, xs)], -1)
        b, s, d = x.shape
        h = int(s ** 0.5)
        x = x.view(b, h // self.f, self.f, h // self.f, self.f, d).permute(0, 1, 3, 2, 4, 5)
        return self.proj(x.reshape(b, (h // self.f) ** 2, d * self.f * self.f))


class VisionFeats:
    def __init__(self, vit, locs):
        self.vit, self.locs = vit, locs
        want = {(l, "RC2" if m == "RC2post" else m) for l, m in locs}
        self.cap = Capture(vit, want)

    @torch.no_grad()
    def __call__(self, u8):
        out = run_vit(self.vit, to_pixels(u8).bfloat16(), self.cap)
        xs = []
        for l, m in self.locs:
            if m == "RC2post":
                xs.append(self.vit.vision_model.post_layernorm(out[(l, "RC2")]))
            else:
                xs.append(out[(l, m)])
        return xs


def train_mix(seed=0):
    rng = random.Random(seed)
    mix = []
    for s in SKILLS:
        rows = load_qa(f"{s}_train")
        order = []
        while len(order) < PER_SKILL:
            perm = list(range(len(rows)))
            rng.shuffle(perm)
            order += perm
        mix += [dict(rows[i], skill=s) for i in order[:PER_SKILL]]
    rng.shuffle(mix)
    return mix


class TrainDS(torch.utils.data.Dataset):
    def __init__(self, rows, tok):
        self.rows, self.tok = rows, tok

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        p = self.tok(PROMPT.format(q=r["q"]), add_special_tokens=False)["input_ids"]
        a = self.tok(" " + r["a"], add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id]
        return load_image(r["img"]), p + a, len(p)


def collate_train(batch, pad_id):
    u8 = torch.stack([b[0] for b in batch])
    n = max(len(b[1]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (_, t, lp) in enumerate(batch):
        ids[i, :len(t)] = torch.tensor(t)
        lab[i, lp:len(t)] = torch.tensor(t[lp:])
        att[i, :len(t)] = 1
    return u8, ids, lab, att


class EvalDS(torch.utils.data.Dataset):
    def __init__(self, rows, tok):
        self.rows, self.tok = rows, tok

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return load_image(r["img"]), self.tok(PROMPT.format(q=r["q"]), add_special_tokens=False)["input_ids"], i


def collate_eval(batch, pad_id):  # left padding of the text; image tokens sit right before the prompt
    u8 = torch.stack([b[0] for b in batch])
    n = max(len(b[1]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (_, t, _) in enumerate(batch):
        ids[i, n - len(t):] = torch.tensor(t)
        att[i, n - len(t):] = 1
    return u8, ids, att, torch.tensor([b[2] for b in batch])


@torch.no_grad()
def greedy(lm, emb, att, max_new, eos):
    """Greedy decoding from inputs_embeds with a KV cache; positions follow the attention mask (left padding)."""
    pos = (att.cumsum(1) - 1).clamp(min=0)
    out = lm(inputs_embeds=emb, attention_mask=att, position_ids=pos, use_cache=True)
    past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1)
    toks, done = [nxt], nxt == eos
    last = pos[:, -1]
    for _ in range(max_new - 1):
        att = torch.cat([att, torch.ones_like(att[:, :1])], 1)
        last = last + 1
        out = lm(inputs_embeds=lm.get_input_embeddings()(nxt[:, None]), attention_mask=att,
                 position_ids=last[:, None], past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1)
        toks.append(nxt)
        done |= nxt == eos
        if done.all():
            break
    return torch.stack(toks, 1)


def evaluate(lm, conn, feats, tok, dev, out_dir):
    lm.eval()
    conn.eval()
    emb_layer = lm.get_input_embeddings()
    scores = {}
    with open(out_dir / "predictions.jsonl", "w") as pf:
        for s in SKILLS:
            rows = load_qa(f"{s}_test")
            dl = torch.utils.data.DataLoader(EvalDS(rows, tok), batch_size=EVAL_BS, num_workers=6,
                                             collate_fn=lambda b: collate_eval(b, tok.pad_token_id))
            tot = 0.0
            for u8, ids, att, ii in dl:
                u8, ids, att = u8.to(dev), ids.to(dev), att.to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    img = conn(feats(u8))
                    x = torch.cat([img.to(torch.bfloat16), emb_layer(ids)], 1)
                    a = torch.cat([torch.ones(img.shape[:2], dtype=att.dtype, device=dev), att], 1)
                    # left padding sits inside the text part; move it to the front so the mask is contiguous
                    order = torch.argsort(a, dim=1, stable=True)
                    x = torch.gather(x, 1, order[..., None].expand_as(x))
                    a = torch.gather(a, 1, order)
                    gen = greedy(lm, x, a, 10, tok.eos_token_id)
                for g, i in zip(gen.tolist(), ii.tolist()):
                    if tok.eos_token_id in g:
                        g = g[:g.index(tok.eos_token_id)]
                    pred = tok.decode(g).split("\n")[0].strip().rstrip(".")
                    sc = vqa_score(pred, rows[i]["answers"])
                    tot += sc
                    pf.write(json.dumps({"skill": s, "i": i, "pred": pred, "score": sc}) + "\n")
            scores[s] = round(100 * tot / len(rows), 2)
            print(f"eval {s}: {scores[s]:.2f} (n={len(rows)})", flush=True)
    scores["mean"] = round(sum(scores[s] for s in SKILLS) / len(SKILLS), 2)
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["normal", "probe", "control"])
    ap.add_argument("--mode", required=True, choices=["connector", "full"])
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr_conn", type=float, default=1e-3)
    ap.add_argument("--lr_lm", type=float, default=2e-5)
    ap.add_argument("--limit", type=int, default=0, help="debug: train on only this many samples")
    ap.add_argument("--eval_limit", type=int, default=0, help="debug: score only this many per skill")
    ap.add_argument("--eval_only", action="store_true", help="rescore a saved connector.pt without training")
    a = ap.parse_args()
    global EVAL_BS
    EVAL_BS = 2 * a.bs
    seed_all(0)
    dev = "cuda"
    out = R / "vlm" / f"{a.arm}_{a.mode}"
    out.mkdir(parents=True, exist_ok=True)
    locs = [tuple(x) for x in json.loads((R / "arms.json").read_text())[a.arm]]

    from transformers import AutoModelForCausalLM, AutoTokenizer, SiglipVisionModel
    tok = AutoTokenizer.from_pretrained(LM_ID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    vit = SiglipVisionModel.from_pretrained(VIT_ID, torch_dtype=torch.bfloat16).to(dev).eval()
    for p in vit.parameters():
        p.requires_grad_(False)
    lm = AutoModelForCausalLM.from_pretrained(LM_ID, torch_dtype=torch.float32 if a.mode == "full" else torch.bfloat16)
    lm.to(dev)
    for p in lm.parameters():
        p.requires_grad_(a.mode == "full")
    feats = VisionFeats(vit, locs)
    dims = [768 if m == "RC2post" else module_dim(m) for _, m in locs]
    conn = Connector(dims, lm.config.hidden_size).to(dev)
    groups = [{"params": list(conn.parameters()), "lr": a.lr_conn}]
    if a.mode == "full":
        groups.append({"params": list(lm.parameters()), "lr": a.lr_lm})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)

    if a.eval_only:  # load the trained connector, skip training
        conn.load_state_dict(torch.load(out / "connector.pt", map_location=dev))
        meta = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else {
            "arm": a.arm, "mode": a.mode, "locs": locs, "connector_in": sum(dims)}
        t1 = time.time()
        meta["scores"] = evaluate(lm, conn, feats, tok, dev, out)
        meta["eval_minutes"] = round((time.time() - t1) / 60, 1)
        meta["eval_bs"] = EVAL_BS
        (out / "result.json").write_text(json.dumps(meta, indent=2))
        print(json.dumps(meta), flush=True)
        return

    mix = train_mix()
    if a.limit:
        mix = mix[:a.limit]
    dl = torch.utils.data.DataLoader(TrainDS(mix, tok), batch_size=a.bs, shuffle=False, num_workers=8,
                                     drop_last=True, collate_fn=lambda b: collate_train(b, tok.pad_token_id),
                                     prefetch_factor=4)
    steps, warm = len(dl), 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    meta = {"arm": a.arm, "mode": a.mode, "locs": locs, "connector_in": sum(dims),
            "connector_params_M": round(sum(p.numel() for p in conn.parameters()) / 1e6, 2),
            "samples": len(mix), "bs": a.bs, "lr_conn": a.lr_conn, "lr_lm": a.lr_lm if a.mode == "full" else None}
    print(json.dumps(meta), flush=True)
    log = open(out / "train.log", "w")
    emb_layer = lm.get_input_embeddings()
    t0, run = time.time(), 0.0
    lm.train()
    for step, (u8, ids, lab, att) in enumerate(dl, 1):
        u8, ids, lab, att = u8.to(dev, non_blocking=True), ids.to(dev), lab.to(dev), att.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            img = conn(feats(u8))
            x = torch.cat([img, emb_layer(ids).to(img.dtype)], 1)
            am = torch.cat([torch.ones(img.shape[:2], dtype=att.dtype, device=dev), att], 1)
            labels = torch.cat([torch.full(img.shape[:2], -100, device=dev), lab], 1)
            loss = lm(inputs_embeds=x, attention_mask=am, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(conn.parameters(), 1.0)
        if a.mode == "full":
            torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 50 == 0 or step == steps:
            el = time.time() - t0
            msg = (f"step {step}/{steps} loss {run:.4f} {step * a.bs / el:.1f} samples/s "
                   f"eta {(steps - step) * el / step / 60:.1f} min")
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
    meta["train_minutes"] = round((time.time() - t0) / 60, 1)
    meta["peak_vram_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    torch.save(conn.state_dict(), out / "connector.pt")

    if a.eval_limit:
        orig = load_qa
        globals()["load_qa"] = lambda n: orig(n)[:a.eval_limit]
    t1 = time.time()
    meta["scores"] = evaluate(lm, conn, feats, tok, dev, out)
    meta["eval_minutes"] = round((time.time() - t1) / 60, 1)
    (out / "result.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
