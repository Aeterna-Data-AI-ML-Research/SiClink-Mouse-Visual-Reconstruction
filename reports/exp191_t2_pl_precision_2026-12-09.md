# EXP191: T2 pseudo-label precision on top of EXP182 (2026-12-09)

**Verdict: KILL. All four arms fail Rule 1. EXP182 as shipped (ctrl) stays.**

Script: `scripts/run_exp191_t2_pl_precision.py`. Outputs: `runs/exp191_t2_pl_precision/f{0,1}/` (`REPORT.json`, `outer_per_sample.npz`), plus the logs `f{0,1}.log` and `.mem`. Tag: TRANSDUCTIVE. No submit or package was built, and nothing under `sources/**` was touched.

## Setup
- **Refit:** fixed at EXP182's `st_rho0.6_kap1.0_a0.5`, with the same `LdaDay.z_st` cross-fitted KRR. The only thing that changes between arms is which target rows become pseudo-labels.
- **Pseudo-label source:** every arm starts from `mbr(L_live)`, the EXP168 live stack.
- **Arms:**
  - `ctrl`: EXP182 as shipped. Rows ranked by top posterior probability, one row per glyph, top 0.6·G.
  - `margin`: same, but rows ranked by the margin log p1 − log p2.
  - `agree`: keep only rows where the MBR label equals the argmax of the shipped LDA view, then apply the ctrl ranking.
  - `mutual`: keep only mutual-best Sinkhorn pairs, capped at 0.6·G.
  - `calib`: every glyph's best-margin row, with KRR weights set to an isotonic estimate of P(correct | margin). The isotonic fit is cross-fitted on other labelled days only (inner: the other 5 cells; outer: all 6 inner cells). Rows with weight below 0.05 are dropped.
- **Check:** the ctrl outer scores reproduce the EXP182 confirm scores exactly. This is asserted in code: f0 47.8682 / 34.1374, f1 30.9865 / 37.7273.
- **Protocol:** inner LODO over six mouse-day cells, maxmin selection over the four new arms, and advance only if the pooled inner gain is above 0 and both mice are at or above 0. The outer fold is read once. Paired glyph bootstrap vs ctrl.
- **Guard:** one job, nice, 4 threads, MIN_FREE_PCT=22, caffeinate. Lowest free RAM was 31% (other processes were running on the Mac). Wall time was 4.9 + 6.2 min.

## Results
Precision is the share of pseudo-labels whose label is the true glyph, checked against CV truth only. Δ is T2 OCF vs ctrl.

| arm | inner prec (n) f0 / f1 | outer prec (n) f0 / f1 | inner Δ f0 / f1 | outer Δ f0 (z) | outer Δ f1 (z) | pooled outer Δ | verdict |
|---|---|---|---|---|---|---|---|
| ctrl | 0.179 (1322) / 0.218 (1444) | 0.353 (1374) / 0.236 (1444) | 0 / 0 | 0 | 0 | 0 | reference |
| margin | 0.173 / 0.211 | 0.348 / 0.231 | −0.167 / +0.074 | +0.134 (0.55) | −0.423 (−2.06) | −0.145 | KILL |
| agree | **0.245 (524) / 0.244 (744)** | **0.455 (633) / 0.271 (766)** | −0.160 / −0.021 | +0.137 (0.54) | −0.152 (−0.68) | −0.008 | KILL |
| mutual | 0.198 (1159) / 0.221 (1376) | 0.389 (1201) / 0.255 (1343) | −0.116 / +0.058 | +0.128 (0.53) | −0.327 (−1.52) | −0.100 | KILL |
| calib | 0.173 / 0.193 | 0.345 / 0.222 | −0.061 / −0.077 | +0.216 (0.90) | −0.359 (−1.70) | −0.072 | KILL |

- **Inner selection:** f0 picked `calib`, but no arm reached a non-negative maxmin, so it was not advanced. f1 picked `mutual` (mice1 +0.19, mice2 −0.08), also not advanced. Both folds end as KILL_INNER.
- **Outer reads:** these are diagnostic only. They flip sign between folds for every arm: f0 is positive and f1 is negative.

## Takeaways
- **Pseudo-label precision is low.** Inner days are 7–48% correct, and outer days 22–45%. A stricter filter (`agree`) raises precision by about 7–10 points, but it halves the count, and OCF does not move. In this regime the LDA template shift is limited by how many glyphs get labels, not by label noise.
- **Ranking by margin or mutual-best does not beat top-p ranking.** Isotonic calibration (`calib`) is the most stable of the four on f0 (both mice positive). It still loses on f1.
- **What this means for EXP182:** its gain does not come from cleaner labels. Further T2 work should raise how often the first pick is exactly right, not polish the pseudo-labels. This matches EXP190, where exact hits supply 56% of the T2 score.
