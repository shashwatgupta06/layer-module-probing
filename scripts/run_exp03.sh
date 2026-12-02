#!/bin/bash
# Experiment 03 end to end: data, stage-1 probes, skill selection, three connector-only VLMs, ablation.
# One GPU job at a time. Expect ~16 GB of data under data/exp03 and ~1 day on one 16 GB GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
OUT=runs/exp03; mkdir -p $OUT/stage1 $OUT/vlm

download_third() {  # GQA (attribute questions), SAT static, Q-Instruct
  python - <<'PY'
from huggingface_hub import hf_hub_download
D = "data/exp03/third/"
for repo, f in [("lmms-lab-encoder/GQA", "testdev_balanced_images/testdev-00000-of-00001.parquet"),
                ("lmms-lab-encoder/GQA", "testdev_balanced_instructions/testdev-00000-of-00001.parquet"),
                ("lmms-lab-encoder/GQA", "train_balanced_instructions/train-00000-of-00001.parquet"),
                *[("lmms-lab-encoder/GQA", f"train_balanced_images/train-{i:05d}-of-00021.parquet") for i in range(3)],
                ("array/SAT", "SAT_static.parquet"),
                ("q-future/Q-Instruct-DB", "cleaned_labels.json"),
                ("q-future/Q-Instruct-DB", "q-instruct-images.tar")]:
    print(hf_hub_download(repo, f, repo_type="dataset", local_dir=D + repo.split("/")[1]), flush=True)
PY
  mkdir -p data/exp03/third/Q-Instruct-DB/images
  tar -xf data/exp03/third/Q-Instruct-DB/q-instruct-images.tar -C data/exp03/third/Q-Instruct-DB/images
}

# 1. data
python src/exp03_download.py
download_third
python src/exp03_prep.py
python src/exp03_prep.py candidates
python src/exp03_prep.py third

# 2. stage 1: 96 question-aware probes per skill
for s in text count spatial general clevr figure icon ai2d raven gqa qins sat; do
  python src/exp03_probe.py --skill $s > $OUT/stage1/$s.out 2>&1
done

# 3. final skill mix (runs/exp03/skills.json) and the three arms (runs/exp03/arms.json)
python src/exp03_decide.py
python src/exp03_select.py

# 4. three connector-only VLMs, then the ablation of the two wide ones
for arm in normal probe control; do
  python src/exp03_vlm.py --arm $arm --mode connector > $OUT/vlm/${arm}_connector.out 2>&1
done
for arm in probe control; do
  python src/exp03_ablate.py --arm $arm > $OUT/vlm/${arm}_ablation.out 2>&1
done
