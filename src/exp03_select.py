"""Exp 03: turn the stage-1 probe results into the three VLM arms (runs/exp03/arms.json).

normal  = what nanoVLM feeds the LLM: last block output + SigLIP's final LayerNorm ("11/RC2post").
probe   = the best (layer, module) per skill on the probe-val split, de-duplicated.
control = same number of locations and the same widths (same modules), at layers drawn at random (seed 0) from the
          layers that neither the probe arm nor the normal arm uses; the last block output is kept wherever the probe
          arm has it, so probe vs control differ only in the probe-chosen extra locations.
Usage: python src/exp03_select.py
"""

import csv
import json
import random
from pathlib import Path

from exp03_common import N_LAYERS, SKILLS

R = Path("runs/exp03")


def main():
    best, table = {}, {}
    for s in SKILLS:
        rows = [r for r in csv.DictReader(open(R / "stage1" / s / "probe_results.csv"))]
        loc = [r for r in rows if r["module"] != "qonly"]
        top = max(loc, key=lambda r: float(r["val_score"]))
        base = next(r for r in loc if r["layer"] == str(N_LAYERS - 1) and r["module"] == "RC2")
        qonly = next(r for r in rows if r["module"] == "qonly")
        best[s] = [int(top["layer"]), top["module"]]
        table[s] = {"best": f"{top['module']}@{top['layer']}", "best_score": float(top["val_score"]),
                    "RC2@11": float(base["val_score"]), "question_only": float(qonly["val_score"])}
    probe = []
    for s in SKILLS:
        if best[s] not in probe:
            probe.append(best[s])
    used = {l for l, _ in probe} | {N_LAYERS - 1}
    free = [l for l in range(N_LAYERS) if l not in used]
    rng = random.Random(0)
    layers = rng.sample(free, len(probe))
    control = [[l, m] for l, (_, m) in zip(layers, probe)]
    # The control keeps the last block output wherever the probe arm has it, so probe and control differ only in the
    # extra locations.
    control = [[N_LAYERS - 1, "RC2"] if p == [N_LAYERS - 1, "RC2"] else c for p, c in zip(probe, control)]
    arms = {"normal": [[N_LAYERS - 1, "RC2post"]], "probe": probe, "control": control,
            "per_skill": best, "stage1": table}
    (R / "arms.json").write_text(json.dumps(arms, indent=2))
    print(json.dumps(arms, indent=2))


if __name__ == "__main__":
    main()
