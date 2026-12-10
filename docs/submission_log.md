# Daily submission log

This file is the canonical copy of the log.

One Kaggle submit per UTC day; about 43 slots left before 2027-01-20 10:00 UTC. The public LB covers all 30,200 rows, so each submit is an exact read of the final score. Check this log before using a slot.

## Rules for using a slot

1. **Candidate needs a local score increase**: pooled Δ > 0 vs the shipped package, z ≥ 1.5, worst mouse ≥ −0.5, **and no fold negative at either the inner or the outer stage**. (Changed 2026-12-08 after the exp156 LB miss: a single-fold T2 pass is no longer enough.)
2. **One change per submit** where possible, so the LB delta can be attributed (LB Δ × 3 = exact task Δ).
3. **Write the entry before submitting**: what changed, local evidence, expected LB, and what we learn if it is flat or down.
4. **After the score lands**: record the LB, the verdict (KEEP becomes the new base, REVERT keeps the old one), and the CV→LB ratio for that task.
5. **Choosing between candidates**: pick the one with the higher expected LB gain × confidence. Break ties toward the change that teaches more.
6. **Unused day**: if no candidate qualifies, skip the slot rather than submit noise.

**Paused:** decode-only T2 tuning (τ / top-K / MBR variants on the shipped T2 likelihood). The exp156 A/B missed on the LB (CV→LB ratio −0.58), so these need new evidence before using a slot.

## Candidate queue

| Rank | Candidate | Task | Local evidence | Expected LB | Status |
|---|---|---|---|---:|---|
| 1 | exp156 decode (τ 0.24, top-K 20) | T2 | f0 outer +1.12, z 5.35; f1 inner null | +0.1 to +0.35 | submitted 2026-12-08: LB 47.67690 (−0.216) → **REVERT** |
| 2 | EXP166 Hungarian decode on exp70 posterior | T3 | f0 −1.74 / f1 −1.56 (B); all arms negative, z ≤ −8 | — | **KILL** |
| 3 | EXP167 five-seed Retriever ensemble | T3 | f0 +0.050 (z 0.96), f1 −0.096 (z −1.68) | — | **KILL** |
| 4 | exp157a forward twin | T2 | outer +0.48, z 2.21 | +0.05 to +0.15 | on hold (fold-1 analogue exp158 killed) |
| 5 | exp149c T1 shrinkage λ 0.10 | T1 | vs shipped τ (exp149d): f0 −0.014, f4 +0.115 (z 1.48), f5 +0.076 (z 1.10) | — | **fails rule 1** (negative inner fold; exp149c's +0.25 was vs old τ 0.22) |
| 6 | EXP122B γ2 grid past 1.0 | T2 | EXP172: inner lock unchanged on all 4 folds (Δ 0) | — | **NULL** |
| — | Per-task probe submits (blank tasks) | all | no score increase by design | info only | needs approval |

## Log

| UTC date | Package | Change vs base | Why this slot | Expected | Public LB | Δ LB | Verdict |
|---|---|---|---|---|---:|---:|---|
| 2026-11-21 | exp05_inductive | first inductive baseline | — | — | 22.63617 | — | KEEP |
| 2026-11-22 | exp08_transductive | transductive fuse | — | — | 20.86957 | −1.77 | REVERT |
| 2026-11-26 | exp10_mt_s2_sinkhorn | T2 Sinkhorn τ 0.5 | — | — | 24.32489 | +1.69 | KEEP |
| 2026-11-27 | exp16_rc5_sk_s2 | T2 multiscale + RC5 | — | — | 24.86483 | +0.54 | KEEP |
| 2026-11-29 | exp28_krr_baseline_35p72 | identify notebook port | — | — | 35.71766 | +10.85 | KEEP |
| (date?) | exp100_safe_floor | native stacks, all tasks | — | — | 47.66162 | +11.94 | KEEP |
| (date?) | exp121_candidate | T2 + EXP122B LDA | — | — | 47.89296 | +0.23 | KEEP (live) |
| 2026-12-08 | exp156_t2_decode (sha256 e539eb60…48b4) | T2 decode only: τ 0.17 MBR-all → τ 0.24 top-20 restricted MBR; 897/5,496 T2 rows changed (m1 412, m2 485); T1/T3 CSV rows byte-identical to exp121 | Rank-1 queue item; meets rule 1 on T2 primary fold f0 (pooled +1.119, z 5.35, worst mouse +0.78). Caveats: f1 inner −0.075 for this setting; refit ships τ 0.17, so this also moves τ (f0 evidence was K=20 at τ 0.24). Flat/down ⇒ exp156 f0 gain was a fold artifact; drop decode tuning | LB −0.05 to +0.20 | 47.67690 | −0.216 (T2 task Δ −0.648; CV→LB ratio −0.58 vs f0 +1.119) | **REVERT** — exp121 stays live; f0 decode gain did not transfer to session5 (matches f1 inner null); stop T2 decode-only tuning |
| 2026-12-09 | exp168_t2_selftrain | T2 Poisson self-training on EXP121 | rule-1 pass | — | 47.97608 | +0.083 | KEEP (live) |
| 2026-12-10 | exp192_t2_window_tta via notebook moranzavdi/siclink-identify-self-train-lb-47-976 v9 (pixel sha256 2f66d277…4d45; Mac CSV zip 3ff0dd10…4824083) | EXP182 T2 LDA self-training on EXP168 + 5-shift (k=−2..2 ×10 ms) window TTA averaged logits; 852 T2 rasters changed vs EXP182 (m1 289, m2 563), 1,225 vs EXP121; T1/T3 identical | EXP192 rule 1 PASS: tta_shift5 vs EXP182 pooled +0.375, z 2.48, every mouse positive (f0 +0.64, f1 +0.12); EXP182 itself passed rule 1 vs EXP168. Approved by M 2026-12-09 ("send 192 today"). Flat/down ⇒ T2 self-training/TTA gains are fold artifacts; fall back to EXP182 (notebook v7) | LB +0.05 to +0.30 | 48.14393 (ref 59626124) | +0.168 (T2 task Δ +0.504) | **KEEP** — new live; EXP182+EXP192 stack confirmed on LB |
