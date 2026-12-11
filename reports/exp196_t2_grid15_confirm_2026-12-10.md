# EXP196: pre-registered confirm of T2 `tta_grid15` (2026-12-10)

**Status: COMPLETE: FAIL** (pre-registered in 0b0291b). This section was written and committed before any EXP196 run. Results are appended
below the line without changing the registration.

## Hypothesis

EXP195b found that averaging the final EXP182 T2 logits over a 5 shift × 3 width grid of the target-day response
window beats the live EXP192 setting (5 shifts, width 0). On folds 0 and 1 the gain was +0.183 pooled (z 1.91).
That arm was noticed after looking at outer results, so folds 0 and 1 are not evidence for it.

H1: `tta_grid15` > `tta_shift5` (live EXP192) in T2 OCF on held-out days that took no part in any EXP192/EXP195
decision.

## Data

T2 CV folds **2 and 3** (leave-one-day-out, `siclink.exp121_core.common.fold_ctx`):
* fold 2 holds out session2 (trains on sessions 1, 3, 4);
* fold 3 holds out session1 (trains on sessions 2, 3, 4).

EXP192 and EXP195 used folds 0 and 1 only, so these are independent held-out days. Each fold scores all
2,408 seen glyphs per mouse, using the cached EXP122 outer nets, EXP121 base logits and memos for that fold.

## Arms (fixed, no selection)

* **ctrl** = `tta_shift5`: shift k ∈ {−2, −1, 0, 1, 2}, width 0, equal weights. This is the live EXP192.
* **cand** = `tta_grid15`: k ∈ {−2..2} × width w ∈ {−1, 0, +1}, all 15 variants, equal weights.

The transforms, the rebuilt views and the shipped MBR decode are those of
`scripts/run_exp195b_t2_wide_tta.py` (outer path). No hyper-parameter is tuned.

## Protocol

* One outer read per fold. There is no inner stage and no arm selection.
* Statistics: paired glyph bootstrap of cand vs ctrl with `siclink.paired_gate.paired_sample_bootstrap_z`,
  seed 196.
  * per fold: on that fold's 2 × 2,408 rows;
  * pooled: on the 4 × 2,408 rows of folds 2 and 3.
* Also logged, not gated:
  * the EXP182 single-variant (k=0, w=0) score;
  * the exact-hit rate per arm and mouse.

## Pass rule (all must hold)

1. Pooled Δ (cand − ctrl, folds 2 and 3) > 0.
2. Pooled z ≥ 1.5.
3. Worst mouse Δ ≥ −0.5 on every fold.
4. No negative fold: each fold's both-mice Δ > 0.

**PASS** → grid15 becomes a package candidate. Building and submitting a package still needs the usual
approval. **FAIL** → grid15 is dropped and EXP192 stays live.

---

## Results

Run 2026-12-10 11:00–11:12 local, under `runs/_guard/guard.sh` (about 11 min). Script:
`scripts/run_exp196_t2_grid15_confirm.py`. Artifacts: `runs/exp196_t2_grid15_confirm/{f2,f3,REPORT}.json` and the
per-sample npz files. The k=0 metric and LDA views matched the cached fold features (asserted).

| Fold (held out) | Mouse | EXP182 k0 | ctrl (EXP192) | cand (grid15) | Δ cand − ctrl | Hit ctrl → cand |
|---|---|---:|---:|---:|---:|---|
| f2 (session2) | mice1 | 44.527 | 45.558 | 45.779 | +0.221 | 30.11 → 30.40% |
| f2 (session2) | mice2 | 27.017 | 27.280 | 27.077 | −0.203 | 10.42 → 10.09% |
| f2 | both | | | | **+0.009** (z 0.07) | |
| f3 (session1) | mice1 | 32.902 | 32.912 | 33.015 | +0.102 | 16.40 → 16.53% |
| f3 (session1) | mice2 | 30.529 | 30.437 | 30.501 | +0.064 | 12.96 → 12.96% |
| f3 | both | | | | **+0.083** (z 0.78) | |

Pooled over folds 2 and 3 (4 × 2,408 rows): **Δ +0.046, z 0.58**.

| Check | Value | Result |
|---|---|---|
| 1. Pooled Δ > 0 | +0.046 | ✓ |
| 2. Pooled z ≥ 1.5 | 0.58 | ✗ |
| 3. Worst mouse ≥ −0.5 | −0.203 (f2 mice2) | ✓ |
| 4. No negative fold | f2 +0.009, f3 +0.083 | ✓ |

**Verdict: FAIL** (z). grid15 is dropped and EXP192 stays live. The +0.18 seen on folds 0 and 1 was mostly a
selection effect. The true gain, if any, is under about +0.05 on Task 2, which is ≤ +0.02 on the LB.

**Side read (not registered, not gated):** the live EXP192 (ctrl) vs EXP182 k0 on these two fresh days:
* f2: mice1 +1.031, mice2 +0.263;
* f3: mice1 +0.010, mice2 −0.092;
* mean +0.30.

This is consistent with the confirmed LB gain of EXP192 (Task 2 +0.50) and gives independent support for the
live stack.
