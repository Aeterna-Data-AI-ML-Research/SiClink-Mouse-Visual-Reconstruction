# EXP196: pre-registered confirm of T2 `tta_grid15` (2026-12-10)

**Status: PRE-REGISTERED.** This section was written and committed before any EXP196 run. Results are appended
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

*(appended after the run)*
