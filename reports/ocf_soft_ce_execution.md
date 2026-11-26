# OCF-soft CE — patched sparse Top-K + eOCF execution

**Date:** 2026-11-24  
**Script:** `scripts/run_ocf_soft_ce_gate.py` (patch v2)  
**Trainer:** `siclink.exp03_model.train_residual_adapter_ocf_soft`  
**Artifacts:** `runs/ocf_soft_ce/`  
**Submit:** locked · no package · cloud $0 · full-fold n

## Patch applied

1. Sparse Top-K=`24` Q; `T_soft` requested `5.0` → **calibrated ~19.5** so mean self-mass `Q[y,y]=0.635` ∈ `[0.55,0.72]`; tail mass `0` (diag=100 vs neigh≪100 makes raw T=5 collapse to self_mass≈1).
2. Loss `0.5·L_sparse_soft_ce + 0.5·L_eocf + 0.15·cos_true` with `p=softmax(row_z(logits)/0.5)`; same `seed=0`, bs, epochs, features as hard-CE base.
3. Decode: `row_z` → CSLS `β=0.25` → MBR `τ=0.75` on **both** arms; logged Argmax OCF, MBR OCF, Mean Top-20 neighbor OCF.
4. Train once per `(mouse, fold)`; score all 6 slots.
5. Fold-0 early-kill on **Δ_MBR ≥ +0.10** (not Top-20 ID).

## Verdict

**NO_PROMOTE** (EM Δ_est=+0.062 &lt; +0.30).  
**1 slot KEEP:** `S2/mice1` (Δ=+0.371, paired_z=2.91). Champion EM **21.075** / LB **22.63617** unchanged; no package.

## Slot board

| Slot | Fold-0 Δ | Fold-1 Δ | Δ_mean | z | Verdict |
|---|---:|---:|---:|---:|:---:|
| S1/mice1 | +0.168 | −0.161 | +0.003 | 0.03 | KILL (fold1 regress) |
| S2/mice1 | +0.513 | +0.229 | **+0.371** | **2.91** | **KEEP** |
| S3/mice1 | +0.019 | — | — | — | KILL (fold0 &lt;0.10) |
| S1/mice2 | −0.065 | — | — | — | KILL (fold0) |
| S2/mice2 | +0.285 | +0.061 | +0.173 | 1.49 | KILL (Δ/z) |
| S3/mice2 | +0.181 | +0.092 | +0.137 | 2.59 | KILL (Δ&lt;0.20) |

Task EM contrib if only KEEP counted: S1=0, S2=+0.186, S3=0 → **EM Δ=+0.062**.

## Near-miss signal

Neigh20 rose on almost every evaluated fold (visual neighbors improve) while ID-strict gates previously killed this lever — confirms the patched early-kill metric was the right change.

## D — promote / package

`package_eligible=false` · `ALLOW_KAGGLE_SUBMIT=False`.  
Optional next (out of scope): splice **only** `S2/mice1` soft-CE into champion if a follow-up 2-fold EM package clears +0.30 (currently far short alone).
