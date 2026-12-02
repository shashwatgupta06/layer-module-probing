"""Exp 03 data prep: put every skill into one QA format and store 512x512 JPEGs on disk.

Output: data/exp03/img/<image key>.jpg (512x512, q=92) and data/exp03/qa/<skill>_<split>.jsonl with
        {"img": key, "q": question, "a": training target, "answers": list for scoring}

Skills:
  text (TextVQA), count (TallyQA), spatial (VSR caption -> yes/no question), general (VQAv2)   main()
  clevr, figure (FigureQA), icon (IconQA), ai2d, raven (single-image rows)                     main_candidates()
      the_cauldron has train splits only: ~5k held-out test QA on unseen images, train capped at 40k QA
  gqa (GQA attribute questions, official testdev), qins (Q-Instruct short answers), sat (SAT static) main_third()

Usage: python src/exp03_prep.py | python src/exp03_prep.py candidates [skill ...] | python src/exp03_prep.py third [skill ...]
"""

import glob
import io
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

D = Path("data/exp03")
IMG, QA = D / "img", D / "qa"
SIZE = 512


def save_img(args):
    key, data = args
    dst = IMG / f"{key}.jpg"
    if not dst.exists():
        im = Image.open(io.BytesIO(data) if isinstance(data, bytes) else data).convert("RGB")
        im.resize((SIZE, SIZE), Image.BICUBIC).save(dst, quality=92)
    return key


def clean(ans):  # cauldron answers look like "2." / "Net."
    return ans.strip().rstrip(".").strip().lower()


def parquet_rows(name, cols):
    for f in sorted(glob.glob(str(D / name / "**/*.parquet"), recursive=True)):
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            yield from pf.read_row_group(g, columns=cols).to_pylist()


def textvqa(split, pool):
    out, jobs = [], []
    for r in parquet_rows(f"textvqa_{split}", ["image_id", "image", "question", "answers"]):
        key = f"textvqa_{r['image_id']}"
        jobs.append((key, r["image"]["bytes"]))
        answers = [a.strip().lower() for a in r["answers"]]
        out.append({"img": key, "q": r["question"], "a": Counter(answers).most_common(1)[0][0], "answers": answers})
        if len(jobs) >= 512:
            list(pool.imap_unordered(save_img, jobs, 16)); jobs = []
    list(pool.imap_unordered(save_img, jobs, 16))
    return out


def cauldron(name, prefix, pool):
    out, jobs, i = [], [], 0
    for r in parquet_rows(name, ["images", "texts"]):
        key = f"{prefix}_{i:06d}"
        i += 1
        jobs.append((key, r["images"][0]["bytes"]))
        for t in r["texts"]:
            q = t["user"].split("\n")[0].strip()
            a = clean(t["assistant"])
            out.append({"img": key, "q": q, "a": a, "answers": [a]})
        if len(jobs) >= 512:
            list(pool.imap_unordered(save_img, jobs, 16)); jobs = []
    list(pool.imap_unordered(save_img, jobs, 16))
    return out


def tallyqa_test(pool):
    out, jobs, i = [], [], 0
    for r in parquet_rows("tallyqa_test", ["image", "qa"]):
        key = f"tallytest_{i:06d}"
        i += 1
        jobs.append((key, r["image"]["bytes"]))
        for t in r["qa"]:
            a = t["answer"].strip().lower()
            out.append({"img": key, "q": t["question"], "a": a, "answers": [a], "simple": t["is_simple"]})
    list(pool.imap_unordered(save_img, jobs, 16))
    return out


def vqav2_val(pool):
    out, jobs = [], []
    for r in parquet_rows("vqav2_val", ["image_id", "image", "question", "answers", "multiple_choice_answer"]):
        key = f"coco_val_{r['image_id']}"
        jobs.append((key, r["image"]["bytes"]))
        out.append({"img": key, "q": r["question"], "a": r["multiple_choice_answer"],
                    "answers": [x["answer"].strip().lower() for x in r["answers"]]})
    list(pool.imap_unordered(save_img, {k: v for k, v in jobs}.items(), 16))
    return out


def vsr(split, pool):
    out, jobs = [], {}
    for line in open(D / "vsr" / f"{split}.jsonl"):
        r = json.loads(line)
        key = f"vsr_{r['image'].removesuffix('.jpg')}"
        jobs[key] = str(D / "vsr" / "images" / r["image"])
        cap = r["caption"].strip().rstrip(".")
        a = "yes" if r["label"] == 1 else "no"
        out.append({"img": key, "q": f'Is this true: "{cap}"?', "a": a, "answers": [a], "relation": r["relation"]})
    list(pool.imap_unordered(save_img, jobs.items(), 16))
    return out


N_TRAIN_CLS = 40_000  # cap on training questions per added skill


def subsample(rows, n, seed=0):
    import random
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows[:n]


N_TEST_HELD = 5_000  # held-out test QA for skills that only have a training split (the_cauldron)


def cauldron_held_out(name, prefix, pool, full_question=False, n_test=None):
    """Split a train-only cauldron subset by image (seed 0): ~5k test QA, the rest train (capped at 40k QA)."""
    import random
    imgs = list(parquet_rows(name, ["images", "texts"]))
    order = list(range(len(imgs)))
    random.Random(0).shuffle(order)
    test, train, jobs = [], [], []
    for j in order:
        r = imgs[j]
        if len(r["images"]) != 1 or r["images"][0]["bytes"] is None:  # 2-image rows (RAVEN yes/no) or no image bytes
            continue
        key = f"{prefix}_{j:06d}"
        qa = []
        for t in r["texts"]:
            q = t["user"] if full_question else t["user"].split("\n")[0]
            a = clean(t["assistant"].replace("Answer:", ""))
            qa.append({"img": key, "q": q.strip(), "a": a, "answers": [a]})
        dst = test if len(test) < (n_test or N_TEST_HELD) else train
        if dst is train and len(train) >= N_TRAIN_CLS:
            continue
        dst.extend(qa)
        jobs.append((key, r["images"][0]["bytes"]))
    list(pool.imap_unordered(save_img, jobs, 16))
    return train, test


CANDIDATES = {  # skill: (cauldron subset, image prefix, keep full question text (choices), held-out test QA)
    "clevr": ("clevr", "clevr", False, None), "figure": ("figureqa", "figqa", False, None),
    "icon": ("iconqa", "icon", True, None),
    # smaller subsets get smaller test sets
    "ai2d": ("ai2d", "ai2d", True, 1500),
    "raven": ("raven", "raven", False, 3000),  # single-image rows only
    # (CLEVR-Math is not usable: its the_cauldron rows reference image paths without image bytes)
}


def main_candidates(only=None):
    with mp.Pool(10) as pool:
        for skill, (name, prefix, full, n_test) in CANDIDATES.items():
            if only and skill not in only:
                continue
            tr, te = cauldron_held_out(name, prefix, pool, full, n_test)
            for split, rows in [("train", tr), ("test", te)]:
                with open(QA / f"{skill}_{split}.jsonl", "w") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                print(f"{skill}_{split}", {"qa": len(rows), "images": len({r['img'] for r in rows})}, flush=True)


T3 = D / "third"


def gqa_attr(pool):
    """GQA balanced, attribute questions only (types.semantic == 'attr': colour, material, shape, position ...).
    Train: questions whose image is in the first 3 train_balanced_images shards, subsampled to 40k (seed 0).
    Test: the official testdev_balanced attr questions."""
    out = {}
    for split, img_glob, ins in [
            ("train", "GQA/train_balanced_images/*.parquet", "GQA/train_balanced_instructions/train-00000-of-00001.parquet"),
            ("test", "GQA/testdev_balanced_images/*.parquet",
             "GQA/testdev_balanced_instructions/testdev-00000-of-00001.parquet")]:
        have = set()
        for f in sorted(glob.glob(str(T3 / img_glob))):
            pf = pq.ParquetFile(f)
            for g in range(pf.num_row_groups):
                rows = pf.read_row_group(g, columns=["id", "image"]).to_pylist()
                list(pool.imap_unordered(save_img, [(f"gqa_{r['id']}", r["image"]["bytes"]) for r in rows], 16))
                have |= {r["id"] for r in rows}
        q = pq.read_table(T3 / ins, columns=["imageId", "question", "answer", "types"]).to_pylist()
        rows = [{"img": f"gqa_{r['imageId']}", "q": r["question"], "a": r["answer"].strip().lower(),
                 "answers": [r["answer"].strip().lower()]}
                for r in q if r["types"]["semantic"] == "attr" and r["imageId"] in have]
        out[split] = subsample(rows, N_TRAIN_CLS) if split == "train" else rows
    return out["train"], out["test"]


def qinstruct(pool):
    """Q-Instruct (image-quality perception), single-turn short answers (<= 3 words: yes/no, option letters, grades).
    Held-out test = ~5k QA on images disjoint from training (seed 0); train capped at 40k QA."""
    import random
    root = T3 / "Q-Instruct-DB"
    d = json.load(open(root / "cleaned_labels.json"))
    by = {}
    for x in d:
        c = x["conversations"]
        if len(c) != 2 or len(c[1]["value"].split()) > 3:
            continue
        q = c[0]["value"].replace("<image>", "").strip()
        a = clean(c[1]["value"])
        by.setdefault(x["image"], []).append({"q": q, "a": a})
    imgs = sorted(by)
    random.Random(0).shuffle(imgs)
    test, train, jobs = [], [], []
    for im in imgs:
        dst = test if len(test) < N_TEST_HELD else train
        if dst is train and len(train) >= N_TRAIN_CLS:
            break
        key = "qins_" + im.replace("/", "_").rsplit(".", 1)[0]
        path = root / "images" / im
        if not path.exists():
            continue
        jobs.append((key, str(path)))
        dst.extend({"img": key, "q": r["q"], "a": r["a"], "answers": [r["a"]]} for r in by[im])
    list(pool.imap_unordered(save_img, jobs, 16))
    return train, test


def sat_static(pool):
    """SAT static split (synthetic indoor scenes): depth / relative-position multiple choice. Counting questions
    ("How many") dropped (counting is already a skill). Choices listed as A/B/...; answer = letter.
    Images grouped by content hash; ~5k held-out test QA on unseen images (seed 0); train capped at 40k."""
    import hashlib
    import random
    by = {}
    pf = pq.ParquetFile(T3 / "SAT" / "SAT_static.parquet")
    rows_iter = (r for b in pf.iter_batches(batch_size=2000) for r in b.to_pylist())  # streamed: 2.6 GB file
    for r in rows_iter:
        if "how many" in r["question"].lower() or len(r["image_bytes"]) != 1:
            continue
        h = hashlib.md5(r["image_bytes"][0]).hexdigest()[:16]
        ch = eval(r["answers"]) if isinstance(r["answers"], str) else list(r["answers"])
        # SAT lists the correct answer first: shuffle the options (seeded by question + image) so the letter is
        # not a giveaway
        random.Random(r["question"] + h).shuffle(ch)
        letters = "ABCDEFGH"[:len(ch)]
        q = r["question"].strip() + " Options: " + " ".join(f"{l}. {c}" for l, c in zip(letters, ch))
        a = letters[ch.index(r["correct_answer"])].lower()
        by.setdefault(h, {"bytes": r["image_bytes"][0], "qa": []})["qa"].append({"q": q, "a": a})
    keys = sorted(by)
    random.Random(0).shuffle(keys)
    test, train, jobs = [], [], []
    for h in keys:
        dst = test if len(test) < N_TEST_HELD else train
        if dst is train and len(train) >= N_TRAIN_CLS:
            break
        key = "sat_" + h
        jobs.append((key, by[h]["bytes"]))
        dst.extend({"img": key, "q": r["q"], "a": r["a"], "answers": [r["a"]]} for r in by[h]["qa"])
    list(pool.imap_unordered(save_img, jobs, 16))
    return train, test


def main_third(only=None):
    fns = {"gqa": gqa_attr, "qins": qinstruct, "sat": sat_static}
    with mp.Pool(10) as pool:
        for skill, fn in fns.items():
            if only and skill not in only:
                continue
            tr, te = fn(pool)
            for split, rows in [("train", tr), ("test", te)]:
                with open(QA / f"{skill}_{split}.jsonl", "w") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                print(f"{skill}_{split}", {"qa": len(rows), "images": len({r['img'] for r in rows})}, flush=True)


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    with mp.Pool(10) as pool:
        sets = {
            "spatial_train": lambda: vsr("train", pool),
            "spatial_test": lambda: vsr("test", pool),
            "count_test": lambda: tallyqa_test(pool),
            "general_test": lambda: vqav2_val(pool),
            "text_test": lambda: textvqa("val", pool),
            "count_train": lambda: cauldron("tallyqa_train", "tally", pool),
            "general_train": lambda: cauldron("vqav2_train", "vqa", pool),
            "text_train": lambda: textvqa("train", pool),
        }
        stats = {}
        for name, fn in sets.items():
            dst = QA / f"{name}.jsonl"
            if dst.exists():
                rows = [json.loads(l) for l in open(dst)]
            else:
                rows = fn()
                with open(dst, "w") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
            stats[name] = {"qa": len(rows), "images": len({r["img"] for r in rows})}
            print(name, stats[name], flush=True)
    (QA / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["third"]:
        main_third(sys.argv[2:] or None)
    elif sys.argv[1:2] == ["candidates"]:
        main_candidates(sys.argv[2:] or None)
    else:
        main()
