# Layer × module probing: reproduced on ViT-B, extended to a VLM's vision encoder

A study of *Probing Transformer Representations Layer by Layer, Module by Module* (Odonnat, Gnassounou, Chapel,
Tavenard, Redko; arXiv [2611.11531](https://arxiv.org/abs/2611.11531), 2026). The paper finds that the usual probe, the
last block's output, is often not the best feature. You should choose the layer **and** the sub-module inside the
block (LayerNorm, attention output, FFN activation, …).

This repo does three things:

1. **Reproduces the paper's vision numbers on ViT-B** (5 datasets, r ≥ 0.99 against the authors' per-location
   results).
2. **Extends the probing to a VLM's vision encoder** (SigLIP2-B, the encoder used in nanoVLM) on 12 question-answering
   tasks, with question-aware probes. The paper covers image classification only.
3. **Tests whether the probe picks make a better VLM** by training three small VLMs that differ only in which encoder
   locations feed the connector.

Everything ran on one RTX 5060 Ti 16 GB.

```
x ─► LN1 ─► MHA ─► (+) = RC1 ─► LN2 ─► FC1 ─► Act ─► FC2 ─► (+) = RC2   (block output)
```
Locations are written `module@layer`; the usual probe is `RC2` at the last layer.

## 1. Reproduction on ViT-B (experiments 01–02)

ViT-B/16 (ImageNet-21k), all 12 layers × 8 modules, mean-pooled features, logistic regression with C = 1 as in the paper.

| Dataset | Usual probe (RC2, last) | Paper's fixed rule (Act, last) | Best location | Gain | Paper's gain |
|---|---|---|---|---|---|
| CIFAR-10-C speckle noise | 59.7 | −9.7 | Act@4 | +11.4 | +10.5 |
| FGVC Aircraft* | 38.0 | −8.2 | RC1@10 | +3.0 | +3.1 |
| DomainNet Sketch | 36.4 | −7.3 | Act@7 | +5.7 | +6.2 |
| DomainNet Quickdraw | 35.9 | −9.5 | LN1@6 | +6.5 | +6.2 |
| iWildCam | 56.5 | −1.1 | FC2@10 | +5.3 | +5.1 |

\* Half of the paper's training split (only the `train` split was available).

- The per-location accuracies match the authors' published results (Pearson r 0.991–0.9999).
- The best-location gains are real, but they are oracle numbers: the location is picked on the test set.
- The paper's fixed vision rule (FFN activation at the last layer) **hurts ViT-B on every dataset**. The paper
  reports this for ViT-B too; its gains come from larger models.
- No single layer or module wins across datasets.

![exp02](docs/experiments/figures/02_summary.png)

## 2. Probing a VLM's vision encoder on question answering (experiment 03, stage 1)

A pooled image vector cannot answer "how many red cubes?" vs "how many spheres?", so each of the 96 locations gets a
**question-aware attentive probe**:
- the question embedding attends over that location's patch tokens;
- a question-only probe gives the language-prior floor.

Locations are scored on held-out *training* questions, never on test sets.

| Skill | Question only | Last layer | Best location | Gain |
|---|---|---|---|---|
| **RAVEN** (pattern puzzles) | 13.6 | 11.3 | **LN1@6: 27.7** | **+16.4** |
| **IconQA** (icon / diagram puzzles) | 32.5 | 42.5 | **Act@7: 48.6** | **+6.1** |
| Spatial relations (VSR) | 49.4 | 51.6 | MHA@7: 55.0 | +3.5 |
| GQA attribute questions | 40.1 | 44.6 | RC2@6: 47.4 | +2.8 |
| CLEVR | 43.5 | 46.1 | RC2@6: 48.4 | +2.3 |
| Counting (TallyQA), text reading (TextVQA) | — | — | last layer | 0 |
| FigureQA, SAT, Q-Instruct | ≈ question only at every location | | | |

![stage 1](docs/experiments/figures/03_probe_screen.png)

- **Abstract and diagram reasoning peaks mid-network** (layers 6–7). Counting, text reading and general VQA already
  get the most from the last layer.
- **The best module differs by skill:** LN1 for RAVEN, the FFN activation for IconQA, the attention output for
  spatial relations.
- **Choosing the best of 96 noisy probes needs a multiple-comparison correction.** A task at chance level everywhere
  (SAT) still reached 2.4 SE above the last layer at its best location.

## 3. Does a VLM built from the probe picks do better? (experiment 03, stages 2–3)

Setup: frozen SigLIP2-B and SmolLM2-360M, nanoVLM connector (64 image tokens), connector-only training on 240k
questions from 6 skills. Three VLMs:
- **normal:** the last block;
- **probe-informed:** the 6 probe-picked locations;
- **control:** the last block plus 5 random unpicked locations, the same width as probe-informed.

| Skill (test questions) | Normal | Probe-informed | Control |
|---|---|---|---|
| Counting (3,227) | 47.3 | 46.9 | **53.0** |
| Spatial (2,195) | 54.2 | 54.9 | 53.8 |
| CLEVR (5,000) | 46.4 | 45.9 | **48.6** |
| FigureQA (5,008) | 50.8 | 50.1 | 50.4 |
| IconQA (5,000) | 44.0 | 47.2 | **53.2** |
| RAVEN (3,000) | 13.4 | **15.4** | 13.0 |
| Mean | 42.7 | 43.4 | **45.3** |

- **Feeding several encoder locations helps** detail-heavy skills (IconQA, counting), with nothing lost elsewhere.
- **Probe-chosen locations did not beat a random set of the same width**, except on RAVEN, the strongest probe
  signal.
- **Ablation:** swapping one location's features for another image's shows IconQA **relies on the FFN activation**
  in both VLMs. The cost is −13 points at layer 7 (its probe pick) and −19 at layer 4 (in the control); other skills
  barely use it. The probes found the right module; the VLM used an earlier layer more than the probe predicted.

## Limitations

- **Experiment 3:**
  - one training seed (the SEs cover test-set noise only);
  - connector-only training (language model frozen);
  - a 0.46B model at 512 px.
- **Selection rule:** the threshold was tightened during the screen (before the final mix was chosen), and is
  documented.
- **Experiments 1–2:** gains are oracle maxima over 96 locations, picked on the test set, as in the paper.
- **Not run:**
  - a second random control draw;
  - a diversity-aware probe set;
  - connector + language-model training;
  - the paper's language-model results.

## Repository

```
docs/experiments/    full write-ups: setup, every table, run notes (01, 02, 03)
results/             curated outputs: per-location probe scores, VLM scores, ablation tables
src/                 extraction, probes, VLM training and scoring, figures
scripts/             download_exp02.sh, run_exp03.sh (experiment 3 end to end)
```

Experiments 01–02 use the authors' extraction code, [waldo](https://github.com/ambroiseodt/waldo) (MIT). It is
expected under `third_party/waldo/` and is not included here. Main dependencies: PyTorch, transformers 5.5,
huggingface_hub, pyarrow, scikit-learn, matplotlib.

## License

MIT
