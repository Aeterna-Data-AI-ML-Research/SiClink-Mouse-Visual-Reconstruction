# EXP203: per-mouse receptive-field (RF) coverage weighting of the T2 glyph kernel (2026-12-11)

**Verdict: FAIL (rule 1).** The v2 corrected map is the valid run: pooled −0.158, z −1.30. The arm advances at inner
on both folds but loses at outer on fold 0. EXP192 stays live. No package was built and nothing was submitted. The
T3 version was not run: it was conditional on T2 showing signal.

## Motivation

The host note says each mouse's canvas is mapped onto its receptive fields, so sensitivity across the 64×64
canvas is non-uniform and mouse-specific; for example, the upper edge is weak in mice2. The idea is to down-weight
canvas regions the units can't see when measuring glyph similarity.

## Setup

* **Script:** `scripts/run_exp203_204_t2_kernels.py` with `ONLY=EXP203`, arms `rf25` and `rf50`.
* **Kernel swap.** Same swap as EXP204: the LDA view, EXP182 LdaDay and EXP168 Day self-training get the new kernel.
  L_base and the metric view stay as shipped, and the control is asserted equal to EXP192.
* **Sensitivity map.** Built per cell from the cell's SOURCE days only (the outer cell uses the 3 training days, the
  held-out day is never used):
  * per-pixel 2-fold-CV ridge R² of the 16×16 glyph, predicted from glyph-mean responses;
  * upsampled, smoothed with σ 2, and scaled by the interior 99th percentile;
  * glyph images are multiplied by w = floor + (1 − floor)·map, floor ∈ {0.25, 0.5}, before rich_features → RBF.
* **v1 bug, run discarded.** Pixels that are blank in every glyph (the border) got R² = 0/0 → 1. The v1 weighting was
  therefore close to a uniform rescaling plus a boost at the glyph edge, so it did not test the hypothesis. The v1
  numbers are kept only in `runs/exp203_204_t2_kernels/` and are not used: pooled −0.039, z −0.33. In v2,
  constant pixels get R² = 0.
* **Measured maps (fold 0, interior R² ×100):**
  * mice1: 1–16, highest at the left/right stroke margins;
  * mice2: 1–13, top rows 2–4 (weak, as the host note says) and mid rows 7–9 highest.
  * The maps are weak and fairly flat; the units decode only a few % of per-pixel variance anywhere.

## Results (v2, Δ OCF vs EXP192)

| | f0 mice1 | f0 mice2 | f1 mice1 | f1 mice2 | Pooled (z) |
|---|---:|---:|---:|---:|---:|
| inner rf25 (selected on both folds) | +0.102 | +0.103 | +0.150 | +0.084 | |
| inner rf50 | +0.059 | −0.023 | +0.192 | +0.022 | |
| **outer rf25** | −0.448 | −0.280 | +0.027 | +0.070 | **−0.158 (−1.30)** |
| outer rf50 | −0.112 | +0.068 | −0.249 | +0.198 | −0.024 (−0.21) |

**Rule 1:** inner ok on both folds; outer f0 negative, worst cell −0.448 → **FAIL**.

## Reading

* **This is the same inner/outer split as EXP204.** Any kernel change that softens the crisp similarity helps at
  inner and does not hold at outer. In the outer cells the 5-seed metric view, built on the original templates,
  dominates, and the changed LDA/self-train views conflict with it.
* **There is little to weight.** The decodability map is flat at a low level (≤16% R²). The units see the whole
  canvas about equally poorly at the single-pixel scale, so reweighting the canvas has little to work with.
* **Takeaway for the protocol.** For kernel-level changes, inner selection on the EXP121 inner models is optimistic,
  because their metric view is a single weak net. A fair test of the RF or acuity idea would retrain the metric nets
  on the new templates, which a later experiment would have to do.

**Artifacts:** `runs/exp203_204_t2_kernels_exp203_v2/REPORT_f{0,1}.json` (with full R² maps per cell),
`per_sample_f{0,1}.npz`, `GATE_f01.json`, `run.log`.
