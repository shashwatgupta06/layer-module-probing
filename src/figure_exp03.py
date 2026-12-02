"""Figure for exp 03 stage 1: last-layer vs best-location probe score per skill (docs/experiments/figures/03_probe_screen.png)."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results/exp03/stage1")
SKILLS = [("raven", "RAVEN puzzles"), ("icon", "IconQA"), ("spatial", "Spatial (VSR)"), ("gqa", "GQA attributes"),
          ("ai2d", "AI2D diagrams"), ("clevr", "CLEVR"), ("general", "General VQA"), ("count", "Counting (TallyQA)"),
          ("text", "Text reading (TextVQA)"), ("figure", "FigureQA"), ("sat", "SAT depth/position"),
          ("qins", "Q-Instruct quality")]


def main(out):
    rows = []
    for key, name in SKILLS:
        r = list(csv.DictReader(open(R / f"{key}.csv")))
        loc = [x for x in r if x["module"] != "qonly"]
        top = max(loc, key=lambda x: float(x["val_score"]))
        last = float(next(x for x in loc if x["layer"] == "11" and x["module"] == "RC2")["val_score"])
        q = float(next(x for x in r if x["module"] == "qonly")["val_score"])
        rows.append((name, q, last, float(top["val_score"]), f"{top['module']}@{top['layer']}"))
    fig, ax = plt.subplots(figsize=(9, 6.6), dpi=180)
    ys = list(range(len(rows)))[::-1]
    for y, (name, q, last, best, loc) in zip(ys, rows):
        ax.plot([last, best], [y, y], color="#9aa4b2", lw=2, zorder=1)
        ax.scatter([q], [y], marker="|", s=160, color="#6b7280", zorder=2)
        ax.scatter([last], [y], s=46, color="#8a93a3", zorder=3)
        ax.scatter([best], [y], s=46, color="#2f5fd0", zorder=3)
        lab = "last layer" if loc == "RC2@11" else f"{loc}  +{best - last:.1f}"
        ax.text(max(best, last) + 1.2, y, lab, va="center", fontsize=9, color="#1a1e26")
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=9.5)
    ax.set_xlabel("Probe score on held-out training questions (%)")
    ax.set_xlim(0, 75)
    ax.grid(axis="x", color="#e3e6eb", lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.scatter([], [], s=46, color="#8a93a3", label="last block (RC2@11)")
    ax.scatter([], [], s=46, color="#2f5fd0", label="best of 96 locations")
    ax.scatter([], [], marker="|", s=160, color="#6b7280", label="question only (no image)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.09), ncol=3, fontsize=8.5, frameon=False)
    ax.set_title("SigLIP2-B: where each skill's information lives (question-aware probes, 12 layers x 8 modules)",
                 fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/experiments/figures/03_probe_screen.png")
