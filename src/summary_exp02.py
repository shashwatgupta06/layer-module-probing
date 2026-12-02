"""Exp 02 cross-dataset summary figure + table from runs/exp02/*/summary.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SETS = [("aircraft-wds", "Aircraft*"), ("domainnet-sketch", "Sketch"), ("domainnet-quickdraw", "Quickdraw"), ("iwildcam", "iWildCam")]
rows = []
for d, name in SETS:
    s = json.loads(Path(f"runs/exp02/{d}/summary.json").read_text())
    o, p = s["ours"], s["paper"]
    b = o["baseline_RC2@100"]
    rows.append((name, b, o["Act@100"] - b, o["G_layer"], o["G_joint"], o["oracle_location"], p["G_joint"], s["diff_ours_minus_paper"]["pearson_r"]))
print("| Dataset | Baseline | Act@last (paper rule) | Best layer, RC2 only | Best layer × module | where | paper G_joint | r vs paper |")
print("|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]:.1f} | {r[2]:+.1f} | {r[3]:+.1f} | **{r[4]:+.1f}** | {r[5]} | {r[6]:+.1f} | {r[7]:.3f} |")
x = np.arange(len(rows)); w = 0.26
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, (k, lab, c) in enumerate([(2, "Paper's fixed rule (Act @ last layer)", "#c0504d"), (3, "Best layer, block output only", "#9bbb59"), (4, "Best layer × module (oracle)", "#4f81bd")]):
    v = [r[k] for r in rows]
    bars = ax.bar(x + (i - 1) * w, v, w, label=lab, color=c)
    ax.bar_label(bars, fmt="%+.1f", fontsize=8, padding=2)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows]); ax.set_ylabel("Change vs usual probe (pp)")
ax.set_title("ViT-B: gain over the usual last-layer probe"); ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False); ax.grid(axis="y", alpha=0.3)
fig.savefig("docs/experiments/figures/02_summary.png", dpi=130, bbox_inches="tight")
