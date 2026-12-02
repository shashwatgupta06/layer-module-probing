"""Shared pieces for exp 03: QA data, SigLIP2 layer x module capture, VQA scoring."""

import json
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

D = Path("data/exp03")
SKILLS = ["count", "spatial", "clevr", "figure", "icon"]  # base mix; the final mix comes from skills.json
if Path("runs/exp03/skills.json").exists():  # final mix after the candidate screens (written by exp03_decide.py)
    SKILLS = json.loads(Path("runs/exp03/skills.json").read_text())["skills"]
MODULES = ["LN1", "MHA", "RC1", "LN2", "FC1", "Act", "FC2", "RC2"]
VIT_ID = "google/siglip2-base-patch16-512"
LM_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
N_LAYERS = 12


def load_qa(name):
    return [json.loads(l) for l in open(D / "qa" / f"{name}.jsonl")]


def module_dim(m):
    return 3072 if m in ("FC1", "Act") else 768


def load_image(key):
    """512x512 RGB -> float tensor normalised like SigLIP (mean 0.5, std 0.5)."""
    a = np.array(Image.open(D / "img" / f"{key}.jpg").convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(a).permute(2, 0, 1)  # uint8, normalised on GPU


def to_pixels(u8):
    return (u8.float() / 127.5 - 1.0)


class Capture:
    """Forward hooks on a SiglipVisionModel: grabs the 8 module outputs per encoder layer.

    LN1 = layer_norm1 out, MHA = self_attn out, RC1 = layer_norm2 input (residual after attention), LN2 = layer_norm2
    out, FC1 = fc1 out, Act = fc2 input, FC2 = fc2 out, RC2 = layer out. `want` = set of (layer, module) to keep.
    """

    def __init__(self, vit, want, post=None):
        self.out, self.handles = {}, []
        post = post or (lambda t: t)
        layers = vit.vision_model.encoder.layers
        for l, layer in enumerate(layers):
            mods = {m for (ll, m) in want if ll == l}
            if not mods:
                continue
            def fwd(key):
                def h(_m, _i, o):
                    self.out[key] = post(o[0] if isinstance(o, tuple) else o)
                return h
            def pre(key):
                def h(_m, i):
                    self.out[key] = post(i[0])
                return h
            reg = [("LN1", layer.layer_norm1, fwd), ("MHA", layer.self_attn, fwd), ("RC1", layer.layer_norm2, pre),
                   ("LN2", layer.layer_norm2, fwd), ("FC1", layer.mlp.fc1, fwd), ("Act", layer.mlp.fc2, pre),
                   ("FC2", layer.mlp.fc2, fwd), ("RC2", layer, fwd)]
            for name, mod, kind in reg:
                if name in mods:
                    hook = kind((l, name))
                    self.handles.append(mod.register_forward_pre_hook(hook) if kind is pre
                                        else mod.register_forward_hook(hook))
        self.stop_after = max(l for l, _ in want)

    def remove(self):
        for h in self.handles:
            h.remove()


def run_vit(vit, pix, cap):
    """Run only the encoder layers up to the deepest wanted one; returns cap.out dict."""
    cap.out = {}
    vm = vit.vision_model
    h = vm.embeddings(pix)
    for l, layer in enumerate(vm.encoder.layers[: cap.stop_after + 1]):
        h = layer(h, None)
        h = h[0] if isinstance(h, tuple) else h
    return cap.out


_ARTICLES = {"a", "an", "the"}
_PUNCT = re.compile(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#%^&$:']")
_NUMS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
         "seven": "7", "eight": "8", "nine": "9", "ten": "10"}


def norm_answer(s):
    s = s.lower().strip().replace("\n", " ")
    s = _PUNCT.sub("", s)
    s = re.sub(r"(?<!\d)\.(?!\d)", "", s)
    words = [_NUMS.get(w, w) for w in s.split() if w not in _ARTICLES]
    return " ".join(words)


def vqa_score(pred, answers):
    """Standard VQA accuracy min(#matching humans / 3, 1); single-answer sets reduce to exact match."""
    p = norm_answer(pred)
    gts = [norm_answer(a) for a in answers]
    if len(gts) == 1:
        return float(p == gts[0])
    return min(sum(g == p for g in gts) / 3.0, 1.0)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
