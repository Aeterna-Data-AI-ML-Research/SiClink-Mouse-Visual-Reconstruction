# EXP195: window-shift test-time averaging on all tasks (2026-12-10)

EXP192 (T2: average the final EXP182 logits over 5 response-window shifts) scored LB 48.14393 (+0.168, Task 2 +0.50).
EXP195 asks whether the same trick helps T3 and T1, and whether a wider T2 grid adds more.
All runs are local (Mac MPS/CPU, `runs/_guard/guard.sh`, one job at a time); no packages built, nothing submitted.

**Verdict: no EXP195 arm passes rule 1 as selected.**
* T2 (195b) is the only task with a real signal. The fixed shift × width grid (`tta_grid15`) is positive on both
  folds (pooled +0.183, z 1.91). It was not the arm the protocol selected, though, so it is a candidate for a
  pre-registered confirm, not for a submit.
* T3 (195a) and T1 (195c) are killed.

## Transforms

A variant transforms the target-day 25 × 10 ms query raster and rebuilds every view that can be computed from
raw spikes, with all fitted parameters frozen:
* `k`: shift by k bins, zero fill;
* `w`: linear time stretch by (25 + w) / 25 about bin 0, count-preserving.

The final logits are averaged over the variants, then decoded with the task's shipped decoder.

## 195b: T2, wider grid on top of EXP192 (ctrl = live `tta_shift5`)

Script: `scripts/run_exp195b_t2_wide_tta.py`. It uses the EXP192 machinery: X10, LDA view, EXP168 counts and
EXP182 LDA self-training are rebuilt per variant, and the outer run also rebuilds the EXP122 metric view.
Asserts:
* k=0 features equal the cached features;
* outer k=0 equals the EXP182 confirm score;
* outer ctrl equals the EXP192 `tta_shift5` score.

Arms (17 variants in all):
* `tta_shift7`: k −3..3;
* `tta_grid15`: k −2..2 × w −1, 0, +1;
* `tta_shift5_c2`: k −2..2 with the centre weighted 2;
* `tta_grid15_c2`: grid15 with the centre weighted 2.

| Arm | f0 inner (m1 / m2) | f0 outer Δ (m1 / m2, z) | f1 inner (m1 / m2) | f1 outer Δ (m1 / m2, z) | Pooled outer Δ (z) |
|---|---|---|---|---|---:|
| tta_shift7 | +0.057 / +0.012 | −0.018 (−0.054 / +0.019, −0.11) | **+0.245 / +0.081 (selected)** | +0.000 (−0.111 / +0.112, 0.00) | −0.009 (−0.08) |
| tta_grid15 | +0.153 / +0.059 | +0.263 (+0.324 / +0.203, 1.92) | +0.071 / +0.230 | +0.104 (−0.248 / +0.455, 0.80) | **+0.183 (1.91)** |
| tta_shift5_c2 | +0.049 / +0.063 | −0.030 (−0.003 / −0.057, −0.30) | +0.042 / +0.027 | −0.057 (−0.014 / −0.100, −0.83) | −0.044 (−0.73) |
| tta_grid15_c2 | **+0.144 / +0.059 (selected)** | +0.219 (+0.292 / +0.146, 1.62) | +0.036 / +0.187 | +0.099 (−0.096 / +0.294, 0.84) | +0.159 (1.73) |

**Protocol decision:** the maxmin selection picked grid15_c2 on f0 and shift7 on f1. That gives a pooled outer
Δ of +0.110 with z 1.05, so it **fails rule 1** (z < 1.5).

**Exact-hit rate** (outer, ctrl → grid15):
* f0: m1 33.51 → 33.76%, m2 17.19 → 17.40%;
* f1: m1 14.83 → 14.45%, m2 21.47 → 22.05%.

**Reading:**
* Wider shifts alone (±3) add nothing, and up-weighting the centre hurts. So the gain does not come from more
  shift range.
* Adding the width (time-stretch) axis is what helps. EXP192's own `tta_width` arm was also positive
  (f0 +0.52, f1 +0.12).
* grid15 meets every rule-1 number as a fixed arm: pooled +0.183, z 1.91, worst mouse −0.25, both folds positive
  at inner and outer. But it was chosen after looking at outer results.
* **Recommendation:** a pre-registered confirm (`tta_grid15` fixed, no selection) on T2 folds 2 and 3 (EXP121/EXP172
  use 4 T2 folds) before any package. Expected LB if it holds is about +0.06 (Task 2 +0.18 / 3).

## 195a: T3 on the exp69 Retriever + exp70 union reranker

Script: `scripts/run_exp195a_t3_window_tta.py`. Each CV block is mouse × train session, with the held-out
repeat 4 as the query and all 2,408 seen glyphs as the gallery. Per variant, the query raster is transformed and
the full chain is recomputed: exp69 episodes (time bank, KRR view, Retriever posterior) and the exp70 rescore.
The arms average log(revised) and use the shipped per-row MBR decode.

**Parity caveat:**
* The exp69 Retriever retrain no longer reproduces the EXP166 cache bit-exactly. Its losses differ in the 3rd
  decimal (thread-count float effects), and the k=0 decode agrees with shipped exp70 on 87.6–89.2% of rows.
* The refit ctrl's OCF is within 0.17 of shipped on every mouse and fold (e.g. f0 m1 24.543 vs 24.380).
* So every arm is compared with the **refit's own k=0**, and the variant effect is measured on one fixed model.

| Arm | f0 Δ (m1 / m2, both, z) | f1 Δ (m1 / m2, both, z) | Pooled |
|---|---|---|---:|
| tta_shift3 | −0.125 / +0.143, +0.009, 0.15 | +0.032 / +0.104, +0.068, 1.23 | +0.038 |
| tta_shift5 | −0.107 / +0.136, +0.014, 0.21 | −0.027 / +0.063, +0.018, 0.29 | +0.016 |
| tta_width | −0.018 / +0.116, +0.049, 1.02 | +0.047 / +0.043, +0.045, 0.92 | +0.047 |

**Verdict:** **KILL_F0**. No arm has both mice ≥ 0 on f0. All effects are under 0.07 OCF.

**Exact-hit rate:**
* ctrl 5.98% / 2.34% (f0 m1 / m2) and 6.30% / 2.17% (f1). Arms are within ±0.18 points.
* Every single shifted variant has a lower hit rate than k=0 (e.g. f0 m1: k±1 5.48–5.65%, k±2 5.29–5.33%).
* So T3 evidence is sharply locked to the stimulus-onset window, and averaging only blurs it.
* This differs from T2, where the test day is a different session and its latency can drift.

## 195c: T1 on the shipped Arm_B_iso logits

Script: `scripts/run_exp195c_t1_window_tta.py`. The shipped T1 block logit mixes the frozen exp79/exp83 base
logits with the JointTwinV4 term (gain-invariant Poisson LL of the windowed query counts vs the twin's candidate
rates). Per variant, the twin term is rebuilt from the transformed query raster; the models, rates, reliability,
L84 scale and per-mouse alpha stay frozen. Assert: k=0 equals the shipped block logits.

Only the twin term moves; the base logits cannot be rebuilt from raw spikes here. Decode as shipped
(τ 0.16 / 0.12, forest utility).

| Arm | f0 inner Δ (m1 / m2, z) | f4 outer Δ (m1 / m2, z) | f5 outer Δ (m1 / m2, z) |
|---|---|---|---|
| tta_shift3 (selected) | +0.154 (+0.098 / +0.210, 1.06) | −0.102 (−0.257 / +0.053, −0.67) | −0.122 (+0.032 / −0.276, −0.68) |
| tta_shift5 | +0.140 (−0.084 / +0.365, 0.85) | −0.078 (−0.075 / −0.082, −0.41) | +0.016 (+0.228 / −0.196, 0.08) |
| tta_width | +0.074 (+0.097 / +0.052, 1.19) | +0.041 (+0.087 / −0.005, 0.52) | +0.053 (+0.157 / −0.051, 0.64) |

**Verdict:** **KILL_OUTER**. The selected shift3 has a pooled outer Δ of −0.112, and its worst mouse is −0.276.
`tta_width` is mildly positive on both outer folds (+0.04 / +0.05, z ≤ 0.64), which is not enough to act on.

**Exact-hit rate:**
* ctrl 53.9% / 27.3% (f0), 68.4% / 38.5% (f4), 65.1% / 38.5% (f5).
* Arms move it by under 0.5 points.

## Summary per task

| Task | Best arm (by protocol) | Pooled outer Δ | z | Rule 1 | Verdict |
|---|---|---:|---:|---|---|
| T2 (195b, vs EXP192) | grid15_c2 (f0) / shift7 (f1) | +0.110 | 1.05 | fail (z) | no submit; `tta_grid15` fixed +0.183 z 1.91 → pre-registered confirm |
| T3 (195a, vs refit k=0) | none advanced | +0.047 (width) | ≤ 1.23 | fail | KILL_F0 |
| T1 (195c, vs shipped) | tta_shift3 | −0.112 | −0.68 | fail | KILL_OUTER |

**Artifacts:**
* `runs/exp195b_t2_wide_tta/f{0,1}/REPORT.json` and `outer_per_sample.npz`
* `runs/exp195a_t3_window_tta/REPORT.json` and `f{0,1}_mice{1,2}.npz`
* `runs/exp195c_t1_window_tta/REPORT.json`

`ALLOW_KAGGLE_SUBMIT = False` throughout.
