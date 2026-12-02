"""Per-dataset analysis: our 96 per-location accuracies vs the authors' CSV, summary + figures.

Usage: python src/analyse.py --out runs/exp02/aircraft-wds --paper-name aircraft --label aircraft
Writes runs/exp01/summary.json, runs/exp01/comparison.csv and docs/experiments/figures/01_*.png
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODULES = ["ln1", "mha", "rc1", "ln2", "fc1", "act", "fc2", "rc2"]
NAMES = ["LN1", "MHA", "RC1", "LN2", "FC1", "Act", "FC2", "RC2"]
L = 12
DATASET = None  # set from --paper-name


def grid_from(rows, acc_key="accuracy"):
    g = np.full((L, len(MODULES)), np.nan)
    for r in rows:
        g[int(r["layer"]), MODULES.index(r["module"])] = float(r[acc_key])
    return g


def summarise(g):
    base = g[L - 1, MODULES.index("rc2")]
    li, mi = np.unravel_index(np.nanargmax(g), g.shape)
    rc2 = g[:, MODULES.index("rc2")]
    act = g[:, MODULES.index("act")]
    return {
        "baseline_RC2@100": round(base, 2),
        "Act@100": round(g[L - 1, MODULES.index("act")], 2),
        "best_module_last_layer": NAMES[int(np.nanargmax(g[L - 1]))],
        "G_module": round(np.nanmax(g[L - 1]) - base, 2),
        "best_RC2_layer": int(np.nanargmax(rc2)),
        "G_layer": round(np.nanmax(rc2) - base, 2),
        "best_Act_layer": int(np.nanargmax(act)),
        "best_Act": round(np.nanmax(act), 2),
        "oracle_location": f"{NAMES[mi]}@layer{li}",
        "oracle": round(g[li, mi], 2),
        "G_joint": round(g[li, mi] - base, 2),
    }


def main(out: Path, paper_name: str, label: str):
    global DATASET
    DATASET = paper_name
    ours = grid_from(csv.DictReader(open(out / "probe_results.csv")))
    paper_rows = [r for r in csv.DictReader(open("data/paper_results/cls.csv"))
                  if r["dataset_name"] == DATASET and r["model_name"] == "vit" and r["model_size"] == "base"
                  and r["patch_size"] == "16"]
    paper = grid_from(paper_rows)
    diff = ours - paper
    s = {"ours": summarise(ours), "paper": summarise(paper),
         "diff_ours_minus_paper": {"mean": round(float(np.nanmean(diff)), 2),
                                   "mean_abs": round(float(np.nanmean(np.abs(diff))), 2),
                                   "max_abs": round(float(np.nanmax(np.abs(diff))), 2),
                                   "pearson_r": round(float(np.corrcoef(ours.ravel(), paper.ravel())[0, 1]), 4)}}
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    with open(out / "comparison.csv", "w") as f:
        f.write("layer,module,ours,paper,diff\n")
        for l in range(L):
            for m, name in enumerate(NAMES):
                f.write(f"{l},{name},{ours[l, m]:.2f},{paper[l, m]:.2f},{diff[l, m]:+.2f}\n")
    print(json.dumps(s, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir = Path("docs/experiments/figures")
    figdir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (g, title) in zip(axes, [(ours, "Ours"), (paper, "Paper (authors' CSV)")]):
        im = ax.imshow(g.T, aspect="auto", cmap="viridis", vmin=np.nanmin([ours, paper]), vmax=np.nanmax([ours, paper]))
        ax.set_xticks(range(L)); ax.set_xticklabels(range(L)); ax.set_xlabel("Layer")
        ax.set_yticks(range(len(NAMES))); ax.set_yticklabels(NAMES); ax.set_title(title)
        li, mi = np.unravel_index(np.nanargmax(g), g.shape)
        ax.scatter([li], [mi], marker="*", s=220, c="white", edgecolors="black")
        ax.scatter([L - 1], [MODULES.index("rc2")], marker="o", s=90, facecolors="none", edgecolors="red", linewidths=2)
    fig.colorbar(im, ax=axes, label="Test accuracy (%)")
    fig.suptitle(f"ViT-B/16 on {label}: probe accuracy per layer × module  "
                 "(○ usual probe RC2@last, ★ best)")
    fig.savefig(figdir / f"02_{label}_heatmaps.png", dpi=130, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, c in [("RC2", "tab:red"), ("Act", "tab:blue"), ("LN2", "tab:green"), ("FC1", "tab:gray")]:
        m = NAMES.index(name)
        ax.plot(range(L), ours[:, m], "-o", c=c, label=f"{name} ours", ms=4)
        ax.plot(range(L), paper[:, m], "--", c=c, alpha=0.6, label=f"{name} paper")
    ax.set_xlabel("Layer"); ax.set_ylabel("Test accuracy (%)"); ax.grid(alpha=0.3)
    ax.set_title(f"ViT-B, {label} — accuracy along depth"); ax.legend(ncol=2, fontsize=8)
    fig.savefig(figdir / f"02_{label}_depth_curves.png", dpi=130, bbox_inches="tight")
    print("figures in", figdir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--paper-name", required=True)
    p.add_argument("--label", required=True)
    a = p.parse_args()
    main(Path(a.out), a.paper_name, a.label)
