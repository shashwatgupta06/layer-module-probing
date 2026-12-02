"""Exp 03 data: a fixed subset of shards per skill (resumable HF downloads) + VSR COCO images.

Base skills:  TextVQA (lmms-lab-encoder/textvqa), TallyQA + VQAv2 (HuggingFaceM4/the_cauldron; tests:
              vikhyatk/tallyqa-test, lmms-lab-encoder/VQAv2 validation), VSR (cambridgeltl/vsr_random, COCO images)
Candidates:   clevr, figureqa, iconqa, ai2d, raven (the_cauldron, train only)
GQA / Q-Instruct / SAT are fetched by scripts/run_exp03.sh (download_third).
Usage: python src/exp03_download.py [subset ...]   (writes data/exp03/)
"""

import concurrent.futures as cf
import json
import os
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

OUT = Path("data/exp03")
api = HfApi()


def shards(repo, prefix):
    return sorted(f.path for f in api.list_repo_tree(repo, repo_type="dataset", path_in_repo=prefix.split("/")[0],
                                                     recursive=True)
                  if hasattr(f, "size") and f.path.startswith(prefix) and f.path.endswith(".parquet"))


PLAN = {  # (repo, path prefix, number of shards to take — always the first N, so the subset is fixed)
    "textvqa_train": ("lmms-lab-encoder/textvqa", "data/train-", 999),
    "textvqa_val": ("lmms-lab-encoder/textvqa", "data/validation-", 999),
    "tallyqa_train": ("HuggingFaceM4/the_cauldron", "tallyqa/train-", 3),
    "tallyqa_test": ("vikhyatk/tallyqa-test", "data/test-", 1),
    "vqav2_train": ("HuggingFaceM4/the_cauldron", "vqav2/train-", 2),
    "vqav2_val": ("lmms-lab-encoder/VQAv2", "data/validation-", 2),
    # screened candidates (train-only in the_cauldron; held-out test carved by image in exp03_prep.py)
    "clevr": ("HuggingFaceM4/the_cauldron", "clevr/train-", 3),
    "figureqa": ("HuggingFaceM4/the_cauldron", "figureqa/train-", 1),
    "iconqa": ("HuggingFaceM4/the_cauldron", "iconqa/train-", 1),
    "ai2d": ("HuggingFaceM4/the_cauldron", "ai2d/train-", 1),
    "raven": ("HuggingFaceM4/the_cauldron", "raven/train-", 2),
}


def main(only=None):
    manifest = json.loads((OUT / "manifest.json").read_text()) if (OUT / "manifest.json").exists() else {}
    for name, (repo, prefix, n) in PLAN.items():
        if only and name not in only:
            continue
        files = shards(repo, prefix)[:n]
        for f in files:
            hf_hub_download(repo, f, repo_type="dataset", local_dir=OUT / name)
        manifest[name] = {"repo": repo, "files": files}
        print(name, len(files), "shards", flush=True)
    if only:
        (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return

    vsr = OUT / "vsr"
    (vsr / "images").mkdir(parents=True, exist_ok=True)
    links = set()
    for split in ["train", "dev", "test"]:
        p = hf_hub_download("cambridgeltl/vsr_random", f"{split}.jsonl", repo_type="dataset", local_dir=vsr)
        links |= {json.loads(l)["image_link"] for l in open(p)}

    def get(url):
        dst = vsr / "images" / url.rsplit("/", 1)[-1]
        if dst.exists() and dst.stat().st_size > 0:
            return 0
        for _ in range(3):
            try:
                urllib.request.urlretrieve(url, dst)
                return 1
            except Exception:
                pass
        return -1

    with cf.ThreadPoolExecutor(16) as ex:
        res = list(ex.map(get, sorted(links)))
    manifest["vsr"] = {"repo": "cambridgeltl/vsr_random", "images": len(links), "failed": res.count(-1)}
    print("vsr images", len(links), "failed", res.count(-1), flush=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    import sys
    main(sys.argv[1:] or None)
