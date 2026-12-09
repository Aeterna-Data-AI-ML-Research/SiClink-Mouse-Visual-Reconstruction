# EXP192: T2 test-time averaging over response-window jitter, on top of EXP182 (2026-12-09)

**Verdict: PASS Rule 1** using the arms chosen inside each fold. Pooled outer Δ is **+0.378 OCF** (z **2.74**). Both folds are positive, and the worst mouse in a fold is −0.11.

**Most robust single arm: `tta_shift5`.**
- It is positive for every mouse in every fold, both inner and outer.
- Fixed across both folds it gives pooled +0.375 (z 2.48), with exact hits up on every outer mouse.
- It is the candidate for an EXP182 + TTA package. That package has not been built, needs M's OK, and nothing was submitted.

Script: `scripts/run_exp192_t2_window_tta.py`. Outputs: `runs/exp192_t2_window_tta/f{0,1}/` (`REPORT.json`, `outer_per_sample.npz`) and the logs `f{0,1}.log`/`.mem`. Tag: TRANSDUCTIVE (target-day spikes only, label-free). No model is retrained, and nothing under `sources/**` was touched.

## What it does
The **target day's** raw 25 × 10 ms raster is transformed. Every view that can be rebuilt from raw spikes is then recomputed, with all source-fitted parameters frozen. These parameters are the profile, GEVP filters, mu/sd, sqrt-w, KRR templates, LDA precision, and the outer metric nets.

Views recomputed for each variant:
- X10 features (the exp121 `build_x10` recipe, then EXP182 `mouse_feats` standardisation)
- the LDA view (`Cfg.lz`)
- the EXP168 Poisson self-training counts
- the EXP182 LDA self-training (fixed `st_rho0.6_kap1.0_a0.5`)
- **outer only:** the EXP122 metric view ZO, using the 5 cached outer nets

Views kept frozen because they cannot be rebuilt from raw: the cached `L_base` (LIN/LB) and the inner metric view ZIN. So the inner TTA covers fewer views than the outer TTA.

Variants:
- shift k ∈ {−2..2} bins, with zero fill
- width w ∈ {−1, +1}: linear time-stretch by (25+w)/25

Each arm averages the final EXP182 logits over its variants, then runs the shipped MBR decode (Sinkhorn τ*, utility argmax). Arms:
- `ctrl`: k = 0
- `tta_shift3`: k −1..1
- `tta_shift5`: k −2..2
- `tta_width`: w −1, 0, +1

Checks, asserted in code:
- The k = 0 rebuild reproduces the cached X10 features, ZLIN, ZL and ZO.
- `ctrl` reproduces the EXP182 confirm scores (f0 47.8682 / 34.1374, f1 30.9865 / 37.7273).

Guard: one job at a time, nice, 4 threads, MIN_FREE_PCT=22, caffeinate. Lowest free RAM was 31% (other processes were running on the Mac). Wall time was 7.0 + 6.8 min.

## Results (Δ = T2 OCF vs ctrl = EXP182; hit = exact top-1 rate)

| arm | inner Δ f0 (m1/m2) | inner Δ f1 (m1/m2) | outer Δ f0 (m1/m2), z | outer Δ f1 (m1/m2), z | pooled outer Δ (z) | outer hit Δ, pp (f0 m1/m2; f1 m1/m2) |
|---|---|---|---|---|---|---|
| ctrl | 0 | 0 | 0 | 0 | 0 | hit f0 32.14/16.99 %, f1 14.70/21.30 % |
| tta_shift3 | +0.25 / +0.04 | +0.30 / −0.01 | +0.31 (+0.56/+0.05), z 1.61 | −0.19 (−0.29/−0.09), z −1.02 | +0.059 (0.44) | +0.75/+0.08; −0.33/−0.12 |
| **tta_shift5** | +0.19 / +0.19 | +0.47 / +0.00 | **+0.64** (+1.06/+0.21), z 3.03 | **+0.12** (+0.06/+0.17), z 0.57 | **+0.375 (2.48)** | +1.37/+0.21; +0.12/+0.17 |
| tta_width | +0.13 / +0.09 | +0.45 / +0.18 | +0.52 (+0.88/+0.16), z 2.97 | +0.12 (−0.11/+0.35), z 0.73 | +0.319 (2.58) | +1.00/+0.08; −0.08/+0.46 |

Inner maxmin selection:
- f0 picked **tta_shift5** and advanced.
- f1 picked **tta_width** and advanced.

Rule 1 applied to the selected arms:
- pooled Δ +0.378 > 0 ✓
- z 2.74 ≥ 1.5 ✓
- worst mouse −0.108 ≥ −0.5 ✓
- no negative fold, inner or outer ✓

The same numbers also clear the CHAMPION full-refit gate (Δ ≥ +0.30, z ≥ 2.5).

## Notes
- **Single variants are worse than ctrl.** Every shifted or stretched variant on its own usually has a lower exact-hit rate than k = 0. The gain comes from **averaging**, which smooths latency jitter in the target-day features, not from a better window.
- **Fold 1 is much weaker than fold 0** (+0.12 vs +0.64). Expect LB transfer at the low end, roughly +0.1 to +0.3 on T2, which is +0.03 to +0.1 on the final score.
- **Packaging this needs:**
  - the test-day raster to go through the same 5 variants (shift5);
  - the full EXP182 test refit to be run 5 times and the logits averaged;
  - M's OK, then a log entry in `docs/submission_log.md`.
