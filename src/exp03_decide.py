"""Exp 03: apply the screening rule to the later candidates and write runs/exp03/skills.json (final VLM mix).

Rule (fixed before the screens): a candidate joins if its best non-question-only location beats RC2@11 on the
probe-validation split by >= 2 standard errors, SE = sqrt(p(1-p)/n_val) at the RC2@11 score (independent-sample
approximation; questions sharing an image make it optimistic). At most 3 of the later candidates join (largest
margins in SE).

Threshold raised before the decision ran, after the SAT screen: SAT sat at chance at every location
(question-only 50.1, last layer 50.0) yet its best location reached 2.4 SE. The best of 96 noisy probes clears 2 SE by
chance, so the threshold is raised to a Bonferroni level for 96 one-sided tests at alpha 0.05: z = 3.3 SE. Both
verdicts are recorded.
Base mix: count (last-layer contrast skill), spatial, clevr, figure (near-chance reference), icon.
"""

import csv
import json
import math
from pathlib import Path

R = Path("runs/exp03")
BASE = ["count", "spatial", "clevr", "figure", "icon"]
LATER = ["ai2d", "raven", "gqa", "qins", "sat"]
MAX_ADD = 3
Z = 3.3  # Bonferroni, 96 locations, one-sided alpha 0.05


def main():
    table, passing = {}, []
    for s in LATER:
        f = R / "stage1" / s / "probe_results.csv"
        if not f.exists():
            table[s] = {"status": "no probe result"}
            continue
        rows = list(csv.DictReader(open(f)))
        meta = json.loads((R / "stage1" / s / "meta.json").read_text())
        loc = [r for r in rows if r["module"] != "qonly"]
        top = max(loc, key=lambda r: float(r["val_score"]))
        base = next(r for r in loc if r["layer"] == "11" and r["module"] == "RC2")
        q = next(r for r in rows if r["module"] == "qonly")
        p = float(base["val_score"]) / 100
        se = 100 * math.sqrt(max(p * (1 - p), 1e-4) / meta["n_val"])
        margin = float(top["val_score"]) - float(base["val_score"])
        table[s] = {"best": f"{top['module']}@{top['layer']}", "best": f"{top['module']}@{top['layer']}",
                    "best_score": float(top["val_score"]), "RC2@11": float(base["val_score"]),
                    "question_only": float(q["val_score"]), "margin": round(margin, 2), "se": round(se, 2),
                    "margin_in_se": round(margin / se, 2), "passes_2se": margin >= 2 * se,
                    "passes": margin >= Z * se}
        if margin >= Z * se:
            passing.append((margin / se, s))
    added = [s for _, s in sorted(passing, reverse=True)[:MAX_ADD]]
    out = {"skills": BASE + added, "added": added, "screen": table}
    (R / "skills.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
