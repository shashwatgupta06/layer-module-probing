# Paper notes: what 2611.11531 does and where its headline numbers come from

## 1. What the paper does

A pre-norm transformer block has eight intermediate tensors. The paper probes all of them, at every layer:

```
x ─► LN1 ─► MHA ─► (+) = RC1 ─► LN2 ─► FC1 ─► Act ─► FC2 ─► (+) = RC2  (block output, "residual stream")
```

For gated FFNs (SwiGLU / GeGLU) `Act` is `σ(W1x) ⊙ W3x` — the input to `down_proj` — and FC1 is `W1x`.

For each `(layer ℓ, module m)`:

1. Forward-hook the module (pre-hook for RC1 and, for gated FFNs, Act), mean-pool over content tokens
   (CLS / registers / BOS / EOS / PAD masked out), save to disk.
2. `StandardScaler` → logistic regression, L-BFGS, ℓ2, **C = 1.0 fixed**, ≤1000 iters (vision, cuML) or the
   MTEB default (sklearn, ≤100 iters, 8–16 samples per label for training).
3. Report test accuracy.

Baseline = **RC2@100** (final-layer block output, the usual probe). Three "oracle" gains over it (Eq. 1):

| | searched over | definition |
|---|---|---|
| G_layer | layers, module fixed to RC2 | `max_ℓ acc(ℓ,RC2) − acc(100,RC2)` |
| G_module | modules, layer fixed to last | `max_m acc(100,m) − acc(100,RC2)` |
| G_joint | both | `max_{ℓ,m} acc(ℓ,m) − acc(100,RC2)` |

Models: 15 VFMs (ViT B/L/H on IN-21k, DINOv2 S/B/L/g, DINOv3 S/B/L/7B, AIMv2 L/H/1B/3B) on 18 image datasets;
9 LLMs (Qwen3 1.7/4/8B, Llama3 1/3/8B, Gemma3 1/4/12B) on 24 MTEB(Multilingual) classification tasks.
~144k probe fits in total.

Fixed (no search) recommendations that come out of it: **Act@100** for vision, **LN2@60** for language.

## 2. Where the headline numbers come from (checked in the PDF)

| Claim | Where | What it actually is |
|---|---|---|
| "up to 10.5 pp" for vision | Table 17, ViT-B, **Speckle Noise** (Cifar10-C) column: baseline 60.1 → oracle 70.6 | The **single largest** G_joint cell of 270 model–dataset pairs. The text itself says "up to 10 pp" (Fig. 3). |
| "4.1 points on MTEB" | Table 2, **Qwen3-8B**: baseline 57.6 → oracle 61.6 | The **largest** of 9 LLMs' G_joint. |

What the typical numbers are:

| | ViT | DINOv2 | DINOv3 | AIMv2 |
|---|---|---|---|---|
| Oracle G_joint, avg over 18 datasets (307M models, Table 1) | +4.4 | +2.4 | +1.7 | +1.8 |
| Act@100 (fixed, no search), same | +2.3 | +1.3 | +0.4 | +0.7 |

- Act@100 beats the baseline in 63.7 % of 270 pairs; it recovers 41.9 % of G_joint on average.
- **ViT-B is a counter-example**: Act@100 averages 55.2 vs baseline 61.8 (**−6.6**, Table 17); the same cell that gives
  +10.5 oracle gives −10.5 with Act@100 (49.6).
- LLMs: LN2@60 averages +2.44 pp (range +2.0 to +3.5); recovers 86 % of G_joint. RC2@60 (same depth, residual
  stream) only +0.5 on average — so most of the language gain is the **module**, not the depth.
- Control in the paper: FC1@100 (same 4d width as Act) is *below* baseline, so Act's gain is not just "more features".

## 3. Caveats (written before running anything)

1. **The oracle is picked on the test set.** G_joint = max over ~8 × L locations (96 for ViT-B, 288 for Qwen3-8B) of
   *test* accuracy. That is an upper bound with selection bias, not an achievable result. The headline numbers are
   both oracle maxima. The paper says so ("a posteriori upper bounds"), but the "up to" phrasing hides it.
   Test-set sizes matter: Cifar10-C splits are 80/20 of 10k → 2,000 test images (σ ≈ 1.1 pp per location).
2. **C = 1.0 is never tuned.** Features of width 4d (Act, FC1) and width d (RC2) get the same ℓ2 strength. Part of
   a module "gain" could be a regularisation mismatch that a validation-tuned C would remove.
3. **LN2 vs RC1 after a StandardScaler.** LN2 = RMSNorm(RC1) · γ. The scaler removes any per-channel scale, so γ
   does nothing; the only thing LN2 adds over RC1 is **per-token normalisation before mean pooling**. My hypothesis
   for *why* LN2@60 works: LLM residual streams have a few tokens with huge norms (massive activations), and the
   mean pool over raw RC1/RC2 is dominated by them; normalising each token first gives every token equal weight.
   This is testable in one line (pool RMS-normalised RC1 vs LN2) and is not tested in the paper.
4. **Act vs FC1.** In GELU ViTs Act = GELU(FC1); the gain over FC1 is the nonlinearity (sparse, rectified features
   are more linearly separable after pooling). Paper shows the effect, does not explain it.
5. Gains grow with **transfer difficulty** (Spearman ρ = 0.87 vs mean probing error); near-zero on Flowers / Pets /
   CIFAR-10 — useful framing, observational only.
6. Some cells are degenerate: RxRx1 baselines are 2–8 %, so "+5 pp" there is from near-chance.
