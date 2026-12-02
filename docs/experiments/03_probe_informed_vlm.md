# Experiment 03 — Can layer × module probing choose a VLM's vision features?

**Question.** The paper shows that the best layer and module for a frozen probe is often not the last block. A VLM,
though, feeds its language model the last block of its vision encoder. Two parts:

1. **Probing.** Where in a VLM's vision encoder does the information for different *question-answering skills* live?
   The paper probed image classification only.
2. **Training.** If the VLM's connector is fed the probe-picked locations instead of the last block, does the trained
   VLM score higher on those skills?

## What counts as evidence

| # | Claim | Evidence |
|---|---|---|
| 1 | The probe-informed VLM is more accurate than the normal one on skill Y | accuracy on the same held-out test questions |
| 2 | The gain comes from *which* locations the probe picked, not from more channels | the probe-informed VLM beats a same-width control built from locations the probe did not pick |
| 3 | For skill Y, the trained model relies on the picked location | test-time ablation: replace one location's connector input, re-score every skill |
| 4 | The probe predicted this before training | the ablation pattern across skills matches the probe picks |

**Prediction, written before any VLM was trained:** the VLM gains will be smaller than the probe gains: 0 to +2 points
on skills with a non-last pick, about 0 elsewhere. Reasons:
- the picks are the best of 96 noisy scores;
- the probe-informed input keeps the last layer, so it can only add information;
- one linear connector serves every skill;
- the language model is frozen.

## Related work

- **Multi-layer input at the same token count:** Dense Connector ([2405.13800](https://arxiv.org/abs/2405.13800))
  concatenates hand-picked layers along channels. That is the same mechanism as the probe-informed arm here, with the
  layers chosen by hand.
  - Related: MMFuser ([2410.11829](https://arxiv.org/abs/2410.11829)), instruction-guided fusion
    ([2501.08443](https://arxiv.org/abs/2501.08443)), DeepStack ([2406.04334](https://arxiv.org/abs/2406.04334)).
  - [2611.25713](https://arxiv.org/abs/2611.25713) finds that Qwen3-VL barely uses its deeper DeepStack inputs.
- **Per-task layer preferences:** [2504.21447](https://arxiv.org/abs/2504.21447) reports that deep layers suit OCR and
  shallow/middle layers suit counting and localisation.
- **Selecting a layer before training:** [2608.16263](https://arxiv.org/abs/2608.16263) ranks layers per task without
  training. It works at block level and picks one layer.
- **New here:**
  - locations are chosen by supervised, question-aware probes, per skill and at sub-module granularity;
  - a same-width control separates *which* features from *more* channels;
  - an ablation checks what the trained VLM actually uses.

## Setup

| | |
|---|---|
| Vision encoder | `google/siglip2-base-patch16-512` (12 layers, d = 768, 1,024 patch tokens), frozen, bf16 |
| Language model | `HuggingFaceTB/SmolLM2-360M-Instruct`, frozen (connector-only training) |
| Connector | per-location LayerNorm → concat on channels → pixel shuffle ×4 → one linear (no bias) → 64 image tokens (the nanoVLM design) |
| Images | resized to 512 × 512 (one tile), JPEG q92 |
| Scoring | greedy decoding ≤ 10 tokens; VQA accuracy (min(#humans/3, 1)) where several reference answers exist, exact match otherwise, after standard answer normalisation |
| Seed | 0, one run per arm |
| Hardware | one RTX 5060 Ti 16 GB |

Locations are named `module@layer` with the paper's modules: LN1, MHA (attention output), RC1 (residual after
attention), LN2, FC1, Act (FFN activation), FC2, RC2 (block output).

### Stage 1 — probe every (layer, module) per skill

The paper's probe (mean-pooled image vector + logistic regression) cannot answer question-dependent tasks: one vector
per image cannot tell which object to count or which word to read. Stage 1 therefore uses a **question-aware attentive
probe** at each of the 96 locations, with the same hooks as experiments 01–02:

- the location's tokens, 2 × 2 average-pooled to 256, then LayerNorm;
- question embedding = mean of SmolLM2-360M's last hidden state (frozen);
- 4-head attention pooling with the question as the query → 512-d;
- plus a projection of the question → GELU → linear over the skill's top-1,000 training answers.

All 96 probes, plus a **question-only probe** (no image, the language-prior floor), train on the same batches: 4
epochs, AdamW lr 1e-3, batch 32, cosine schedule. Data: 8,000 train and 2,000 validation questions per skill (fewer
where the set is small), both carved from that skill's **training** split as disjoint image groups. Locations are
chosen on this validation split; the VLM test sets are never used for selection.

**Selection rule for the VLM mix.**
- A skill joins if its best location beats RC2@11 by a clear margin on the validation split.
- The first screens used 2 standard errors. One task at chance level everywhere (SAT, 50.0% question-only) still
  reached 2.4 SE at its best location: the maximum of 96 noisy scores clears 2 SE by chance.
- The threshold was therefore raised to a Bonferroni level for 96 one-sided tests (3.3 SE) **before** the final mix
  was decided.
- Counting, whose probe preferred the last layer, was kept as a contrast skill.
- FigureQA was kept although it failed the screen, as a near-chance reference.

Task formats:
- **Spatial:** VSR captions become `Is this true: "<caption>"?` with a yes/no answer.
- **SAT:** the options are shuffled (with a fixed seed), because SAT lists the correct option first.
- **RAVEN:** only single-image rows are used.
- **Train-only sets:** sets from `HuggingFaceM4/the_cauldron` have no test split, so each gets about 5,000 held-out
  test questions on images not used for training.

### Stage 2 — three VLMs, same data, same order

| Arm | Connector input | Width per patch |
|---|---|---|
| normal | last block + SigLIP's final LayerNorm (what nanoVLM uses) | 768 |
| probe-informed | the best location per skill: RC2@11, MHA@7, RC2@6, LN1@11, Act@7, LN1@6 | 6,912 |
| control | RC2@11 plus the same modules at layers drawn at random (seed 0) from layers no probe picked: MHA@10, RC2@0, LN1@2, Act@4, LN1@3 | 6,912 |

The control keeps the last block like the probe-informed arm. The two then differ only in the five extra locations.

Training: 40,000 questions per skill for count (TallyQA), spatial (VSR), CLEVR, FigureQA, IconQA and RAVEN, mixed and
shuffled into 240,000 samples in the same order for every arm. Loss on answer tokens only. AdamW, connector lr 1e-3,
200 warm-up steps then cosine decay, batch 32, one pass. Training took 65 / 75 / 75 minutes per arm.

### Stage 3 — ablation

For each location of a trained wide VLM, its connector input is replaced and every skill is re-scored on the first
2,000 test questions per skill:
- **swap**: the same location's features from another image in the batch. This keeps the input realistic and is the
  measurement used.
- **mean**: the per-channel mean over 256 training images.

Code:
- data: `src/exp03_download.py`, `src/exp03_prep.py`;
- shared pieces: `src/exp03_common.py`;
- stage 1: `src/exp03_probe.py`, `src/exp03_decide.py`;
- stages 2–3: `src/exp03_select.py`, `src/exp03_vlm.py`, `src/exp03_ablate.py`.

`scripts/run_exp03.sh` runs everything in order.

## Results

### Stage 1: where the information lives (probe score on held-out training questions)

| Skill | Question only | Last layer (RC2@11) | Best location | Gain | Gain in SE |
|---|---|---|---|---|---|
| **RAVEN** (pattern puzzles, single image) | 13.6 | 11.3 | **LN1@6: 27.7** | **+16.4** | 20.0 |
| **IconQA** (icon / diagram puzzles) | 32.5 | 42.5 | **Act@7: 48.6** | **+6.1** | 5.6 |
| Spatial (VSR) | 49.4 | 51.6 | MHA@7: 55.0 | +3.5 | 2.7 |
| GQA, attribute questions | 40.1 | 44.6 | RC2@6: 47.4 | +2.8 | 2.5 |
| AI2D (science diagrams) | 25.3 | 26.3 | Act@7: 28.9 | +2.6 | 2.0 |
| CLEVR | 43.5 | 46.1 | RC2@6: 48.4 | +2.3 | 2.1 |
| General VQA (VQAv2) | 25.4 | 30.4 | LN1@11: 31.4 | +1.0 | 1.0 |
| Counting (TallyQA) | 50.1 | 60.5 | RC2@11 | 0 | — |
| Text reading (TextVQA) | 11.8 | 16.1 | RC2@11 | 0 | — |
| FigureQA | 49.3 | 49.4 | LN1@11: 51.5 | +2.1 | 1.9 |
| SAT (depth / relative position) | 50.0 | 50.0 | LN1@0: 52.6 | +2.6 | 2.4 |
| Q-Instruct (image quality) | 48.6 | 48.5 | RC2@0: 48.8 | +0.2 | 0.2 |

- **Abstract and diagram reasoning peaks mid-network** (RAVEN, IconQA, layers 6–7). Counting, text reading and
  general VQA prefer the last layer.
- **The best module differs by skill:** LN1 for RAVEN, the FFN activation for IconQA and AI2D, the attention output
  for spatial relations.
- FigureQA, SAT and Q-Instruct stay at the question-only level at every location: the frozen encoder at 512 px does
  not expose what they need to this probe.
- TextVQA answers are only 47% covered by the probe's 1,000-answer list, so text scores are low by construction. They
  only rank locations against each other.
- SE assumes independent questions. CLEVR, FigureQA and SAT have about 10 questions per image, so their true SE is
  larger.

![stage 1](figures/03_probe_screen.png)

### Stage 2: VLM accuracy on held-out test sets

| Skill (test questions) | Normal | Probe-informed | Control | Probe − normal | Probe − control | ~1 SE of a difference |
|---|---|---|---|---|---|---|
| Counting (3,227) | 47.3 | 46.9 | **53.0** | −0.4 | **−6.1** | 1.2 |
| Spatial (2,195) | 54.2 | 54.9 | 53.8 | +0.6 | +1.1 | 1.5 |
| CLEVR (5,000) | 46.4 | 45.9 | **48.6** | −0.5 | −2.7 | 1.0 |
| FigureQA (5,008) | 50.8 | 50.1 | 50.4 | −0.7 | −0.4 | 1.0 |
| IconQA (5,000) | 44.0 | 47.2 | **53.2** | **+3.2** | **−6.0** | 1.0 |
| RAVEN (3,000) | 13.4 | **15.4** | 13.0 | +2.0 | **+2.4** | 0.9 |
| Mean | 42.7 | 43.4 | **45.3** | +0.7 | −1.9 | |

The SE covers test-set noise only. With one seed, run-to-run variation is not measured. FigureQA (yes/no) and RAVEN
(8 options) stay near chance for all three VLMs.

### Stage 3: which location does each trained VLM rely on? (swap ablation, change in points)

Probe-informed VLM (intact on the subset: count 47.0, spatial 54.4, CLEVR 45.8, FigureQA 49.8, IconQA 48.2, RAVEN 15.2):

| Location removed (probe pick for) | Count | Spatial | CLEVR | FigureQA | IconQA | RAVEN |
|---|---|---|---|---|---|---|
| RC2@11 (count) | −0.6 | −0.6 | −0.1 | 0.0 | −1.7 | −0.7 |
| MHA@7 (spatial) | −0.2 | −1.0 | +0.1 | +0.5 | −1.4 | +0.4 |
| RC2@6 (CLEVR) | +0.1 | −0.6 | +0.2 | +0.1 | −2.3 | −1.0 |
| LN1@11 (FigureQA) | −0.7 | −0.4 | +0.1 | +0.1 | −1.2 | +0.1 |
| **Act@7 (IconQA)** | −1.1 | **−3.5** | −0.3 | +0.4 | **−13.2** | 0.0 |
| LN1@6 (RAVEN) | +0.1 | −0.1 | +0.4 | +0.1 | −2.6 | −0.1 |

Control VLM (intact: count 53.0, spatial 54.1, CLEVR 48.8, FigureQA 49.0, IconQA 52.7, RAVEN 12.7):

| Location removed | Count | Spatial | CLEVR | FigureQA | IconQA | RAVEN |
|---|---|---|---|---|---|---|
| RC2@11 | **−3.2** | +0.5 | −0.4 | +0.8 | −9.5 | −0.7 |
| MHA@10 | −0.4 | +0.7 | 0.0 | +0.3 | −0.7 | +0.2 |
| RC2@0 | 0.0 | −0.1 | 0.0 | +0.3 | −0.6 | +0.2 |
| LN1@2 | 0.0 | −0.6 | −0.2 | +0.5 | −6.1 | +0.6 |
| **Act@4** | −2.0 | −2.8 | −0.4 | +0.6 | **−19.1** | +0.8 |
| LN1@3 | +0.3 | −0.2 | 0.0 | +0.6 | −8.7 | +0.2 |

- **IconQA relies on the FFN activation in both VLMs:** −13.2 when Act@7 (its own probe pick) is swapped out, −19.1
  for Act@4 in the control. The other skills barely use it.
- In the probe-informed VLM no other single location matters much (≤ 2.6). Its set is redundant: LN1@L is a
  normalised copy of the previous block's output, so RC2@11 and LN1@11 carry nearly the same signal.
- Mean replacement agrees, except on Act, where a constant vector is so unlike real activations that every skill
  collapses (count 47 → 0.8). That is an artefact of the method, so the swap rows are the measurement.

## Conclusions

1. **The paper's layer × module effect exists inside a VLM's vision encoder, for some skills.** Abstract and diagram
   reasoning peaks mid-network (RAVEN +16, IconQA +6), with a different best module per skill. Counting, text reading
   and general VQA already get the most from the last layer.
2. **Feeding the connector several encoder locations helps** on detail-heavy skills: IconQA +3 to +9 and counting up
   to +6 over the normal VLM, with nothing lost elsewhere.
3. **Choosing those locations by probing did not beat a random same-width choice**, except on RAVEN (+2.4, the
   strongest probe signal). The control won on counting, CLEVR and IconQA.
4. **The probes found the right module; the depth was off.** IconQA depends on the FFN activation in both VLMs, but
   the VLM made more use of layer 4 than of the probe's layer-7 pick.
5. **Likely reasons the control won (not tested):**
   - **Redundancy.** The probe set covers 3 depths, the control 6.
   - **Probe vs connector.** The probes see 256 pooled tokens from 8,000 questions, and may underrate early-layer
     detail that a per-patch connector trained on 40,000 questions per skill can use.
   - **Chance.** This is one random draw.

**Limits:**
- one seed;
- connector-only training;
- a 0.46B model at 512 px;
- a selection threshold that was tightened during the screen (before the final mix was chosen).

**Not run:**
- a second random control draw;
- a probe-informed set built for diversity (the best location per depth band);
- a second seed;
- connector + language-model training.

## Files

- `results/exp03/stage1/<skill>.csv`: `layer,module,val_score` per location (layer −1 = question-only).
- `results/exp03/arms.json`: the locations each VLM reads, plus the stage-1 summary.
- `results/exp03/skills.json`: the screening decision with margins in SE.
- `results/exp03/vlm/<arm>.json`: settings and per-skill test scores.
- `results/exp03/vlm/<arm>_ablation.csv`: the ablation rows (intact, then each location × {mean, swap}).
