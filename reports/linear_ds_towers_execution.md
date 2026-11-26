# Linear DS towers — one-shot keep/kill report

**Date:** 2026-11-24  
**Script:** `scripts/run_linear_ds_towers.py`  
**Artifacts:** `runs/linear_ds_towers/`  
**Submit:** `ALLOW_KAGGLE_SUBMIT=False` · no package · cloud $0

## Verdict

**NO_PROMOTE.** Paired-sample `z` gate fixed and applied. Towers D / C / L6 all **KILL** on first shot. Champion EM **21.075** / public LB **22.63617** unchanged.

## Step 0 — paired-sample `z` (DONE)

Replaced N=2 fold-std `z` with bootstrap `z` on `d_i = ocf_cand[i]−ocf_base[i]`, plus `Δ_fold0≥0` and `Δ_fold1>0`.

| Slot | Δ_mean | paired_z | broken fold-std z | Verdict |
|---|---:|---:|---:|---|
| S2/mice1 | −0.006 | −0.04 | −0.01 | KILL |
| S2/mice2 | +0.001 | +0.01 | +0.00 | KILL |
| S3/mice1 | +0.065 | **1.04** | **11.37** | KILL (Δ&lt;0.20) |
| S3/mice2 | −0.035 | −0.64 | −0.64 | KILL |

`mymlfw` `assert_promote_gates` now prefers `paired_sample_deltas` when present (`src/mymlfw/campaign/multitask.py`).

## Step 1 — Tower D raw 30 kHz (DONE → KILL)

Latency / burst / Anscombe onset–sustained + LOO local baseline → Shrinkage-LDA fused with exp03 (fixed τ=0.75, β=0.25). Top-20 recall **fell**; OCF regresses on all tested slots (S2 both, S3/mice2). **Dropped.**

## Step 2 — Forward-V1 column-centered (DONE → KILL)

Column-standardized FWD logits never beat pure exp03 on S2 (cand≡base → Δ=0). Remaining S3 FWD aborted after S2 failure (anti-loop). **Dropped.**

## Step 3 — L6 open-font (DONE → HARD KILL)

Font available (system Heiti/Songti). **No glyph↔unicode map** in dataset → `mean_seen_match_ocf=0 < 70`. Immediate kill; no GB2312 expand.

## Step 4 — package

Skipped (`promote=false`, `em_delta_est=0`). No `exp10` zip.

## Next (outside this linear pass)

1. Build/publish `glyph_unicode.json` (official charset) before any L6 retry.  
2. New S3/mice2 signal must not be another τ/CSLS/binned retune.  
3. Keep using paired-sample `z` for all future promotes.
