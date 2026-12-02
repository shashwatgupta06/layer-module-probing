"""Extract pooled ViT-B features at all 12 layers x 8 modules for one dataset (train + test), fp16 on disk.

Uses the authors' waldo model adapter, hooks, pooling and preprocessing; datasets via waldo's
build_dataset (same splits as the paper) except Aircraft, which comes from a webdataset mirror.

Usage: python src/extract.py --dataset domainnet-sketch --out runs/exp02/domainnet-sketch
Datasets: aircraft-wds | domainnet-sketch | domainnet-quickdraw | iwildcam
"""

import argparse
import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np

DATA = Path("data")


class WdsAircraft:
    """clip-benchmark/wds_fgvc_aircraft: torchvision split 'train' (3,334) / 'test' (3,333), 100 variants."""

    def __init__(self, split: str, transform):
        self.items, self.transform = [], transform
        for tar_path in sorted((DATA / "aircraft_wds" / split).glob("*.tar")):
            with tarfile.open(tar_path) as t:
                files = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
            for name in sorted(k for k in files if k.endswith(".jpg")):
                self.items.append((files[name], int(files[name[:-4] + ".cls"])))
        self.n_classes = 100

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image

        b, y = self.items[i]
        return self.transform(Image.open(io.BytesIO(b)).convert("RGB")), y


def build(name: str, mode: str, transform):
    if name == "aircraft-wds":
        return WdsAircraft("train" if mode == "train" else "test", transform)
    from waldo.data.vision.factory import build_dataset

    save_dir = {"iwildcam": DATA / "iwildcam"}.get(name, DATA / "domainnet")
    ds, _ = build_dataset({"dataset_name": name, "save_dir": save_dir, "mode": mode, "transform": transform})
    return ds


def main(args):
    import torch
    from torch.utils.data import DataLoader
    from waldo.data.vision.factory import build_transform
    from waldo.models.vision.vit import ViT, ViTConfig

    torch.manual_seed(42)
    out = Path(args.out)
    model = ViT(ViTConfig(model_size="base", patch_size=16, pooling="content", device="cuda"))
    transform = build_transform(224, "static")
    meta = {"dataset": args.dataset}
    for split in ["train", "test"]:
        ds = build(args.dataset, split, transform)
        d = out / "feats" / split
        d.mkdir(parents=True, exist_ok=True)
        loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, shuffle=False,
                            pin_memory=True, persistent_workers=False)
        mm, labels, row, t0 = {}, np.zeros(len(ds), dtype=np.int64), 0, time.time()
        for bi, (pix, y) in enumerate(loader):
            emb = model.get_embeddings(pixel_values=pix.to("cuda", non_blocking=True))
            for key, t in emb.items():
                if key not in mm:
                    mm[key] = np.lib.format.open_memmap(d / f"{key}.npy", mode="w+", dtype=np.float16,
                                                        shape=(len(ds), t.shape[1]))
                mm[key][row: row + len(t)] = t.float().clamp(-65000, 65000).numpy().astype(np.float16)
            labels[row: row + len(pix)] = np.asarray(y)
            row += len(pix)
            if bi % 50 == 0:
                print(f"{split} {row}/{len(ds)} {row / (time.time() - t0):.0f} img/s", flush=True)
        assert row == len(ds)
        np.save(d / "labels.npy", labels)
        for m in mm.values():
            m.flush()
        meta[split] = {"n": len(ds), "seconds": round(time.time() - t0, 1), "n_classes_seen": int(len(np.unique(labels)))}
        print(split, meta[split], flush=True)
    meta["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (out / "extract_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    main(p.parse_args())
