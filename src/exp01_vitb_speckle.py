"""Experiment 01 — ViT-B/16 (IN-21k) on CIFAR-10-C Speckle Noise, severity 5.

Probes all 12 layers x 8 modules with the authors' own model adapter, preprocessing, pooling and
train/test split (waldo), then fits StandardScaler + logistic regression (C=1, L-BFGS, tol 1e-4,
max_iter 1000) per location, as in the paper.

Stages:
  extract  one pass over train and test, pooled features saved to disk as float32 .npy per location
  probe    one logistic regression per location, results to CSV

Usage:
  python src/exp01_vitb_speckle.py extract --data data/cifar10_c --out runs/exp01
  python src/exp01_vitb_speckle.py probe   --out runs/exp01 --jobs 4
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

MODULES = ["ln1", "mha", "rc1", "ln2", "fc1", "act", "fc2", "rc2"]
N_LAYERS = 12
SEVERITY = 5
CORRUPTION = "speckle_noise"


def load_split(data_dir: Path, train: bool):
    from waldo.data.vision.factory import deterministic_split

    start = (SEVERITY - 1) * 10_000
    images = np.load(data_dir / f"{CORRUPTION}.npy", mmap_mode="r")[start : start + 10_000]
    labels = np.load(data_dir / "labels.npy")[start : start + 10_000].astype(np.int64)
    idx = deterministic_split(data=images, train_size=0.8, train=train)
    return np.asarray(images[idx]), labels[idx]


def extract(args):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from waldo.data.vision.factory import build_transform
    from waldo.models.vision.vit import ViT, ViTConfig

    torch.manual_seed(42)
    out = Path(args.out)
    model = ViT(ViTConfig(model_size="base", patch_size=16, pooling="content", device="cuda"))
    transform = build_transform(224, "static")

    class DS(Dataset):
        def __init__(self, x, y):
            self.x, self.y = x, y

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            return transform(Image.fromarray(self.x[i])), self.y[i]

    meta = {}
    for split in ["train", "test"]:
        x, y = load_split(Path(args.data), train=(split == "train"))
        d = out / "feats" / split
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "labels.npy", y)
        loader = DataLoader(DS(x, y), batch_size=args.batch_size, num_workers=4, shuffle=False)
        mm, row, t0 = {}, 0, time.time()
        for pix, _ in loader:
            emb = model.get_embeddings(pixel_values=pix.to("cuda"))
            for key, t in emb.items():
                if key not in mm:
                    mm[key] = np.lib.format.open_memmap(
                        d / f"{key}.npy", mode="w+", dtype=np.float32, shape=(len(x), t.shape[1])
                    )
                mm[key][row : row + len(t)] = t.float().numpy()
            row += len(pix)
        for m in mm.values():
            m.flush()
        meta[split] = {"n": len(x), "seconds": round(time.time() - t0, 1), "n_locations": len(mm),
                       "dims": sorted({int(m.shape[1]) for m in mm.values()})}
        print(split, meta[split], flush=True)
    meta["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (out / "extract_meta.json").write_text(json.dumps(meta, indent=2))


def _probe_one(feat_dir: str, key: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = Path(feat_dir)
    xtr, ytr = np.load(d / "train" / f"{key}.npy"), np.load(d / "train" / "labels.npy")
    xte, yte = np.load(d / "test" / f"{key}.npy"), np.load(d / "test" / "labels.npy")
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, tol=1e-4, max_iter=1000,
                                                             solver="lbfgs", random_state=42))
    t0 = time.time()
    clf.fit(xtr, ytr)
    acc = 100.0 * (clf.predict(xte) == yte).mean()
    n_iter = int(np.max(clf[-1].n_iter_))
    return key, acc, n_iter, round(time.time() - t0, 1)


def probe(args):
    from joblib import Parallel, delayed

    out = Path(args.out)
    keys = [f"block_{l}_{m}" for l in range(N_LAYERS) for m in MODULES]
    res = Parallel(n_jobs=args.jobs, verbose=5)(delayed(_probe_one)(str(out / "feats"), k) for k in keys)
    with open(out / "probe_results.csv", "w") as f:
        f.write("layer,module,accuracy,n_iter,fit_seconds\n")
        for key, acc, n_iter, sec in res:
            _, l, m = key.split("_")
            f.write(f"{l},{m},{acc:.2f},{n_iter},{sec}\n")
    print("wrote", out / "probe_results.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["extract", "probe"])
    p.add_argument("--data", default="data/cifar10_c")
    p.add_argument("--out", default="runs/exp01")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    extract(a) if a.stage == "extract" else probe(a)
