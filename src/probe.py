"""Fit the GPU logistic-regression probe (same objective as sklearn, C=1) at all 96 locations of one run.

Usage: python src/probe.py --out runs/exp02/domainnet-sketch [--only baseline]
  --only baseline   fit just the usual probe (RC2 at the last layer)
Writes <out>/probe_results.csv (layer,module,accuracy,n_iter,fit_seconds); appends, skipping done locations.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gpu_probe import fit_predict  # noqa: E402

MODULES = ["ln1", "mha", "rc1", "ln2", "fc1", "act", "fc2", "rc2"]


def main(args):
    out = Path(args.out)
    d = out / "feats"
    ytr, yte = np.load(d / "train" / "labels.npy"), np.load(d / "test" / "labels.npy")
    n_classes = int(max(ytr.max(), yte.max()) + 1)
    locs = [(11, "rc2")] + [(l, m) for l in range(12) for m in MODULES if (l, m) != (11, "rc2")]
    if args.only == "baseline":
        locs = locs[:1]
    res_path = out / "probe_results.csv"
    done = set()
    if res_path.exists():
        done = {tuple(r.split(",")[:2]) for r in res_path.read_text().splitlines()[1:]}
    else:
        res_path.write_text("layer,module,accuracy,n_iter,fit_seconds\n")
    for l, m in locs:
        if (str(l), m) in done:
            continue
        t0 = time.time()
        xtr = np.load(d / "train" / f"block_{l}_{m}.npy", mmap_mode="r")
        xte = np.load(d / "test" / f"block_{l}_{m}.npy", mmap_mode="r")
        pred, n_iter = fit_predict(xtr, ytr, xte, n_classes)
        acc = 100.0 * (pred == yte).mean()
        with open(res_path, "a") as f:
            f.write(f"{l},{m},{acc:.2f},{n_iter},{time.time() - t0:.1f}\n")
        print(f"layer {l:2d} {m:4s} acc {acc:6.2f} iters {n_iter:4d} {time.time() - t0:5.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--only", choices=["baseline", "all"], default="all")
    main(p.parse_args())
