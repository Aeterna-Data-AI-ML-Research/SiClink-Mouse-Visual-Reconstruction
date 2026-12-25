# EXP204: acuity-matched (blurred) glyph templates on T2 (2026-12-11)

**Verdict: FAIL (rule 1).** The arm advances at inner on both folds (blur2), but every outer cell for blur2 and
blur3 is negative, and all fixed arms are negative pooled. EXP192 stays live. No package was built and nothing was
submitted. The T3 version was not run: it was conditional on T2 showing signal.

## Motivation

The host note "[Official] Experimental Setup and Visual Stimulus Paradigm" says mouse acuity is about 0.4–0.6
cycles/degree, i.e. low-resolution encoding. Templates built from blurred glyphs should match what V1 actually
sees.

## Setup

* **Script:** `scripts/run_exp203_204_t2_kernels.py` (EXP204 = arms `blur{1,2,3}`), MPS, about 18 minutes per fold.
* **Kernel swap.**
  * The glyph image kernel (rich_features → RBF) is rebuilt from glyphs blurred with Gaussian σ ∈ {1, 2, 3} px.
  * The recipe at σ=0 reproduces the cached `kernel_t2` bit-exactly (asserted).
  * The swap covers every view EXP192 recomputes from raw: the LDA view (KRR templates), EXP182 LdaDay
    self-training, and EXP168 Day self-training (KRR rates, reliability, refits).
  * L_base and the metric view stay as shipped: the metric nets were trained on the original templates.
  * Outputs stay the crisp glyphs and the utility is unchanged.
* **Control:** equals the EXP192 inner and outer scores per cell (asserted).
* **Protocol.** Inner maxmin over mouse × source-day cells (EXP121 inner models), outer read once, rule 1 pooled over
  f0+f1.

## Results (Δ OCF vs EXP192)

Inner (mean over 3 source days):

| Arm | f0 mice1 | f0 mice2 | f1 mice1 | f1 mice2 |
|---|---:|---:|---:|---:|
| blur1 | +0.030 | +0.067 | +0.016 | +0.040 |
| **blur2** (selected, both folds) | +0.042 | +0.078 | +0.502 | +0.334 |
| blur3 | −0.018 | +0.068 | −0.189 | +0.145 |

Outer (one read):

| Arm | f0 mice1 | f0 mice2 | f1 mice1 | f1 mice2 | Pooled (z) |
|---|---:|---:|---:|---:|---:|
| blur1 | −0.381 | +0.037 | −0.248 | −0.170 | −0.191 (−1.58) |
| **blur2** (selected) | −0.260 | −0.193 | −0.227 | −0.573 | **−0.313 (−1.98)** |
| blur3 | −0.327 | −0.249 | −0.193 | −0.721 | −0.373 (−1.97) |

**Rule 1:** pooled −0.313, z −1.98, worst −0.573; inner is ok but outer is not → **FAIL**.

## Reading

* **Inner and outer disagree consistently.** Blurring helps at inner (positive on every cell) and hurts at outer
  (negative on 11 of 12 cells).
* **The likely reason is the metric view.** In the inner cells the LDA and self-trained views carry more of the
  decision, because the inner metric view ZIN is a weaker single-seed net. In the outer cells the 5-seed metric
  view, which keeps the crisp-kernel templates, dominates. The blurred LDA/self-train views then conflict with it
  instead of complementing it.
* **The shipped kernel features are already acuity-matched.** `rich_features` contains Gaussian σ 4 coarse maps and
  σ 4/6 oriented energy next to the crisp glyph features, so extra blur mainly destroys the crisp component the
  shipped fuse relies on.
* **Closed for T2.** Blur is not worth taking to T3, whose exp69/exp70 kernel uses the same rich features.

**Artifacts:** `runs/exp203_204_t2_kernels/REPORT_f{0,1}.json`, `per_sample_f{0,1}.npz`, `GATE_f01.json`, `run.log`.
