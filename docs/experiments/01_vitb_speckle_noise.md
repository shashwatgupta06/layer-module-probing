# Experiment 01 — ViT-B on CIFAR-10-C Speckle Noise (severity 5)

**Question.** Do we get the paper's improvement over the usual final-layer probe on ViT-B, on the dataset where the paper
reports its largest vision gain (+10.5 pp, Table 17)?

## Setup

| | |
|---|---|
| Model | `google/vit-base-patch16-224-in21k` (86M, 12 layers, d = 768, FFN 3072), fp32 |
| Data | CIFAR-10-C `speckle_noise`, severity 5 (images 40000–49999), the paper's deterministic 80/20 split (seed 42): 8,000 train / 2,000 test |
| Preprocessing | resize 224, centre crop, ImageNet mean/std (waldo `build_transform(224, "static")`) |
| Locations | 12 layers × 8 modules (LN1, MHA, RC1, LN2, FC1, Act, FC2, RC2) = 96 |
| Pooling | mean over the 196 patch tokens, CLS excluded (waldo `pooling="content"`) |
| Probe | `StandardScaler` + sklearn `LogisticRegression(C=1, lbfgs, tol=1e-4, max_iter=1000, random_state=42)` |
| Code | `src/exp01_vitb_speckle.py`; model adapter, hooks, transform and split imported from the authors' `waldo` (4c3dbf8) |
| Reference | the authors' per-location accuracies, `analysis/results/runs/cls.csv` in waldo (Git LFS), copied to `data/paper_results/` |

Differences from the paper:
- The paper fits the probe with **cuML** on GPU; this run uses **sklearn** on CPU with the same settings (waldo's own CPU path).
- Data: the official Zenodo tar was downloading at ~0.4 MB/s, so the run uses the Hugging Face mirror
  `xinlinzz/cifar-10-c` (lossless PNG), decoded to the original `.npy` layout (`data/cifar10_c_mirror/`). Checks: 50,000
  images, file size identical to the original (153,600,128 bytes), labels are the CIFAR-10 test labels repeated 5×.
  Byte comparison against the official Zenodo file (2026-12-01): `speckle_noise.npy` and `labels.npy` are byte-identical.

## Run log

| When | What | Where |
|---|---|---|
| 2026-12-01 | feature extraction, ViT-B, train + test, GPU | `runs/exp01/feats/`, `runs/exp01/extract.log` |

## Results (2026-12-01)

**Reproduced.** All 96 locations agree with the authors' CSV: mean |difference| 0.19 pp, max 1.55 pp, Pearson
r = 0.9992 (`runs/exp01/comparison.csv`, `summary.json`). sklearn vs cuML makes no material difference.

| | Ours | Paper |
|---|---|---|
| Baseline RC2 @ last layer | 59.65 | 60.1 |
| Act @ last layer (paper's fixed vision rule) | 50.00 (**−9.65**) | 49.65 |
| Best layer, residual stream only (G_layer) — RC2 @ layer 6 | 68.10 (+8.45) | 68.25 (+8.15) |
| Best module, last layer only (G_module) — LN1 @ 11 | 61.40 (+1.75) | 61.40 (+1.3) |
| **Best layer × module (G_joint) — Act @ layer 4** | **71.00 (+11.35)** | 70.6 (+10.5) |

![depth curves](figures/01_depth_curves.png)
![heatmaps](figures/01_heatmaps.png)

What the numbers say:
- **The gain is real and lands at the same place**: Act at layer 4 (tied with layer 5 at 71.0 in our run).
- **Most of it is depth, not module.** Moving the usual probe from layer 11 to layer 6 gives +8.45 of the +11.35.
  Switching to Act on top adds ~2.9 more (Act beats RC2 by 3–6 pp at layers 2–7).
- **The paper's fixed vision rule fails here**: Act at the last layer collapses to 50.0, ~10 pp *below* the baseline.
  Act is the best module in the middle of the network and the worst at the end.
- Caveats: the oracle is chosen on the 2,000-image test set (σ ≈ 1.0 pp per location; selection over 96 locations
  inflates it somewhat). No validation-based selection was run. Four early-layer fits (FC1 @ 0–2, FC2 @ 0) hit
  max_iter = 1000 — far from the best locations, so irrelevant to the headline.

Timing: extraction 41.5 s (train) + 10.8 s (test), peak VRAM 1.7 GB; 96 probe fits 5.4 min on CPU (4 jobs).

## How to read the logs

- `runs/exp01/extract.log` — extraction stdout (per-split time, locations, dims); `extract_meta.json` — the same + peak VRAM.
- `runs/exp01/feats/{train,test}/block_{layer}_{module}.npy` — pooled features (float32), `labels.npy`.
- `runs/exp01/probe_results.csv` — `layer,module,accuracy,n_iter,fit_seconds` per location (test accuracy, %).
