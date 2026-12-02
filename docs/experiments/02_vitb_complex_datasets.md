# Experiment 02 — ViT-B on complex datasets: baseline probe, then the paper's layer × module probing

**Question.** On genuinely complex datasets, how good is the usual probe (last-layer block output), and how much does
the paper's method add: the fixed rule (Act at the last layer) and the best layer × module pair?

Datasets: FGVC Aircraft, DomainNet Sketch, DomainNet Quickdraw and iWildCam: harder and more varied than the noisy
CIFAR-10 of experiment 01.

## Setup

Same as exp 01 (ViT-B/16 IN-21k fp32, waldo adapters / hooks / pooling / preprocessing, 12 × 8 = 96 locations,
StandardScaler + multinomial logistic regression, C = 1), with two changes forced by dataset size:

- **Probe fitted on GPU** (`src/gpu_probe.py`): full-batch L-BFGS on the same objective as sklearn
  (mean CE + ‖W‖² / 2Cn, bias unpenalised), tol 1e-4, max_iter 1000. Validated against sklearn on all 96 exp 01
  locations: mean |diff| 0.11 pp, max 0.50, same best location, identical baseline.
- **Features stored as fp16** (the validation above used fp16 inputs).

| Dataset | Classes | Train / test | Split | Source |
|---|---|---|---|---|
| FGVC Aircraft | 100 variants | **3,334** / 3,333 | torchvision `train` / `test` | HF mirror `clip-benchmark/wds_fgvc_aircraft` |
| DomainNet Sketch | 345 | 80 / 20 (seed 42) | waldo deterministic split | official zip (BU) |
| DomainNet Quickdraw | 345 | 80 / 20 (seed 42) | waldo deterministic split | official zip (BU) |
| iWildCam (WILDS v2.0) | 182 | 129,809 / 42,791 (OOD test) | WILDS official | HF mirror `pangwei/wilds-iwildcam` (sha256 matches its SHA256SUMS) |

Deviation — **Aircraft**: the paper trains on `trainval` (6,667 images). Oxford's server ran at ~50 KB/s and every
mirror found holds only `train` (3,334), so the probe here sees half the paper's training data; absolute accuracies
are lower, the comparison of probe locations is on equal terms. 

Code: `src/extract.py` (features), `src/probe.py` (probes; `--only baseline` first), `src/analyse.py` (vs paper CSV).

## Run log

| When | What | Where |
|---|---|---|
| 2026-12-01 | Aircraft: extract (39 s), baseline probe, 96 probes | `runs/exp02/aircraft-wds/` |
| 2026-12-01 | Quickdraw: extract (12 + 3 min, ~190 img/s), baseline, 96 probes (~16 min) | `runs/exp02/domainnet-quickdraw/` |
| 2026-12-01 | Sketch: extract (~7 min), baseline, 96 probes | `runs/exp02/domainnet-sketch/` |
| 2026-12-01 | iWildCam: data from HF mirror `pangwei/wilds-iwildcam` (sha256 checked; CodaLab stalled and cannot resume), extract (15.6 min, ~160 img/s), baseline, 96 probes | `runs/exp02/iwildcam/` |

## Results

### Summary (2026-12-01)

Change in test accuracy (pp) vs the usual probe (block output RC2 at the last layer):

| Dataset | Baseline | Paper's fixed rule (Act @ last) | Best layer, RC2 only | **Best layer × module** | where | paper | r vs paper (96 loc.) |
|---|---|---|---|---|---|---|---|
| Aircraft* | 38.0 | −8.2 | +2.1 | **+3.0** | RC1 @ 10 | +3.1 | 0.991 |
| Sketch | 36.4 | −7.3 | +2.5 | **+5.7** | Act @ 7 | +6.2 | 1.000 |
| Quickdraw | 35.9 | −9.5 | +5.9 | **+6.5** | LN1 @ 6 | +6.2 | 0.997 |
| iWildCam | 56.5 | −1.1 | +0.7 | **+5.3** | FC2 @ 10 | +5.1 | 0.997 |

\* half the paper's training split (see Setup).

![summary](figures/02_summary.png)

1. **The paper's per-location numbers reproduce** on all four (r ≥ 0.991; mean |diff| 0.13–0.39 pp on the three
   datasets with the paper's exact split). Every best-location gain is within 0.5 pp of the paper's.
2. **Choosing layer and module improves on the usual probe everywhere: +3.0 to +6.5 pp.** But these are oracle
   numbers — the location is picked by test accuracy among 96.
3. **The paper's fixed vision rule (Act @ last layer) hurts ViT-B on every dataset**, by 1–10 pp. The paper reports
   this too (Table 17); its "Act@100 helps" claim rests on the other model families.
4. **Depth vs module varies by dataset.** Quickdraw: depth alone gives 5.9 of 6.5. iWildCam: depth gives 0.7, the
   module (FC2 @ 10) gives the rest. Sketch: about half each. **No single layer or module wins** across the four
   (RC1 @ 10, Act @ 7, LN1 @ 6, FC2 @ 10), so the gain needs a search over locations.

Not measured yet: how much of the oracle survives when the location is chosen on a validation split.

### Aircraft (half training set)

| | Ours | Paper (trainval) |
|---|---|---|
| **Baseline** RC2 @ last layer | **38.01** | 44.64 |
| Paper's fixed rule: Act @ last layer | 29.79 (**−8.2**) | 35.19 (−9.4) |
| Best layer, block output only (RC2 @ 9) | 40.11 (+2.1) | 46.86 (+2.2) |
| Best module, last layer (RC1) | 39.21 (+1.2) | 45.72 (+1.1) |
| **Best layer × module (RC1 @ layer 10)** | **41.04 (+3.0)** | 47.76 (+3.1) |

Per-location agreement with the paper: Pearson r = 0.991, offset −6.6 pp (half the training data).

![aircraft depth](figures/02_aircraft_depth_curves.png)

### DomainNet Quickdraw (138,000 train / 34,500 test, 345 classes)

| | Ours | Paper |
|---|---|---|
| **Baseline** RC2 @ last layer | **35.89** | 36.40 |
| Paper's fixed rule: Act @ last layer | 26.38 (**−9.5**) | 26.48 (−9.9) |
| Best layer, block output only (RC2 @ 6) | 41.83 (+5.9) | 41.99 (+5.6) |
| Best module, last layer (LN1) | 38.71 (+2.8) | 39.11 (+2.7) |
| **Best layer × module (LN1 @ layer 6)** | **42.43 (+6.5)** | 42.57 (+6.2, LN1 @ 7) |

Per-location agreement: mean |diff| 0.39 pp, r = 0.997. Eleven fits hit max_iter = 1000 (FC1 at most layers, FC2 @ 0–1);
the best of them (FC1 @ 6, 41.09) is below the top location, so the headline is unaffected.

![quickdraw depth](figures/02_quickdraw_depth_curves.png)

### DomainNet Sketch (56,308 train / 14,078 test, 345 classes)

| | Ours | Paper |
|---|---|---|
| **Baseline** RC2 @ last layer | **36.36** | 36.18 |
| Paper's fixed rule: Act @ last layer | 29.09 (**−7.3**) | 28.76 (−7.4) |
| Best layer, block output only (RC2 @ 8) | 38.88 (+2.5) | 38.81 (+2.6) |
| **Best layer × module (Act @ layer 7)** | **42.07 (+5.7)** | 42.38 (+6.2) |

Per-location agreement: mean |diff| 0.13 pp, max 0.38, r = 0.9999. Here the module matters more than the depth:
depth alone gives +2.5, Act at layer 7 adds another +3.2.

![sketch depth](figures/02_sketch_depth_curves.png)

### iWildCam (129,809 train / 42,791 OOD test, 182 classes; 102 appear in test)

| | Ours | Paper |
|---|---|---|
| **Baseline** RC2 @ last layer | **56.50** | 56.62 |
| Paper's fixed rule: Act @ last layer | 55.41 (−1.1) | 55.38 (−1.2) |
| Best layer, block output only (RC2 @ 10) | 57.15 (+0.7) | 56.74 (+0.1) |
| Best module, last layer (FC2) | 58.77 (+2.3) | 58.88 (+2.3) |
| **Best layer × module (FC2 @ layer 10)** | **61.78 (+5.3)** | 61.71 (+5.1) |

Per-location agreement: mean |diff| 0.32 pp, r = 0.997. Here depth alone barely helps; the module carries the gain.
33 fits hit max_iter = 1000, all in layers 0–6 (best of them 53.7), far below the top location.

![iwildcam depth](figures/02_iwildcam_depth_curves.png)

## How to read the logs

- `runs/exp02/<dataset>/extract.log` — throughput lines and per-split summary; `extract_meta.json` adds peak VRAM.
- `runs/exp02/<dataset>/probe.log` — one line per location; `probe_results.csv` — `layer,module,accuracy,n_iter,fit_seconds`.
- `runs/exp02/<dataset>/summary.json`, `comparison.csv` — our numbers vs the authors' per-location CSV.
