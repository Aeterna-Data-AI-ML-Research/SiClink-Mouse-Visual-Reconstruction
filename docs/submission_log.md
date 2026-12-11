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
| 7 | **EXP168 T2 self-training** (st_rho0.4_kap4.0_r2_a0.25), `submissions/exp168_t2_selftrain` sha256 8dd6a69e…68de4a | T2 | Fixed-setting outer reads: f0 +0.406 (m1 +0.362, m2 +0.450, z 2.33), f1 +0.254 (m1 +0.101, m2 +0.407, z 1.63); 2-fold mean +0.330, z ≈ 2.8 (approx.). Inner: every mouse mean ≥ 0 on both folds (f0 m2 +0.011 lowest). Ctrl arm (no self-training) ≈ 0. New target-day evidence, not decode-only tuning. Package: live T2 replay parity 2748/2748 both mice; 709/5,496 T2 rows changed; T1/T3 untouched | +0.03 to +0.15 | submitted 2026-12-09: LB 47.97608 (+0.083) → **KEEP (new live)** |
| 8 | **EXP182 T2 LDA-template self-training** (st_rho0.6_kap1.0_a0.5) on top of live EXP168, `submissions/exp182_t2_lda_selftrain` sha256 4f4e9bf0…6422653 | T2 | Fixed-setting outer reads (setting chosen from the inner tables of both folds by best worst-mouse inner gain, after each fold's standard outer read had been seen once): f0 +0.321 (m1 +0.574, m2 +0.069, z 1.25), f1 +0.408 (m1 +0.722, m2 +0.095, z 1.81); 2-fold mean +0.365, combined z ≈ 2.1 (approx.). Inner for this setting: f0 m1 +0.908 / m2 +0.162, f1 m1 +0.843 / m2 +0.118 (all ≥ 0). Ctrl (no self-training) f0 +0.12 / f1 −0.11 to −0.31; oracle +2.6 to +2.9. Caveat: the standard mean-selected reads were mixed (f0 m1 +0.71 / m2 −0.25; f1 m1 +0.21 / m2 −0.15). Package: EXP121 replay + EXP168 parity 2748/2748 both mice; 1,115/5,496 T2 rows changed (m1 450, m2 665); T1/T3 CSV rows identical to EXP168 | +0.03 to +0.15 | approved by M 2026-12-09 14:19 UTC; **superseded 2026-12-09 20:05 UTC by rank 9** (M: send 192 instead); fallback for the Dec 10 slot if EXP192 fails parity; TRANSDUCTIVE tag |
| 9 | **EXP192 T2 window-shift TTA** (average EXP182 log-posteriors over test-day spike-window shifts −2..+2 bins, no retraining) on top of EXP182 | T2 | Outer vs EXP182: 5-shift f0 +0.64 (m1 +1.06, m2 +0.21, z 3.03), f1 +0.12 (m1 +0.06, m2 +0.17); pooled +0.375, z 2.48, every mouse ≥ 0, exact hits up everywhere. Inner-selected (5-shift f0, width f1): pooled +0.378, z 2.74, worst mouse −0.11, no negative fold → passes rule 1. 3-shift arm pooled +0.06 (null); single shifts alone are worse (gain is from averaging). Caveat: f1 much weaker than f0 | +0.03 to +0.10 | **approved by M 2026-12-09 20:05 UTC** ("so send 192 today, no reason to send 182 if its lower"); package `submissions/exp192_t2_window_tta` (zip sha256 3ff0dd10…4083, 852 T2 images changed vs EXP182, T1/T3 identical); notebook moranzavdi/siclink-identify-self-train-lb-47-976 **v9** (STACK=exp192) output pixel-identical to the package (0/30,200 rows differ); submitted 2026-12-10: LB 48.14393 (+0.168) → **KEEP (new live)** |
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
| (date?) | exp121_candidate | T2 + EXP122B LDA | — | — | 47.89296 | +0.23 | KEEP (superseded 2026-12-09 by EXP168) |
| 2026-12-08 | exp156_t2_decode (sha256 e539eb60…48b4) | T2 decode only: τ 0.17 MBR-all → τ 0.24 top-20 restricted MBR; 897/5,496 T2 rows changed (m1 412, m2 485); T1/T3 CSV rows byte-identical to exp121 | Rank-1 queue item; meets rule 1 on T2 primary fold f0 (pooled +1.119, z 5.35, worst mouse +0.78). Caveats: f1 inner −0.075 for this setting; refit ships τ 0.17, so this also moves τ (f0 evidence was K=20 at τ 0.24). Flat/down ⇒ exp156 f0 gain was a fold artifact; drop decode tuning | LB −0.05 to +0.20 | 47.67690 | −0.216 (T2 task Δ −0.648; CV→LB ratio −0.58 vs f0 +1.119) | **REVERT** — exp121 stays live; f0 decode gain did not transfer to session5 (matches f1 inner null); stop T2 decode-only tuning |
| 2026-12-09 | exp168_t2_selftrain (sha256 8dd6a69e…68de4a, ref 59588329) | T2 only: EXP168 target-day self-training (st_rho0.4_kap4.0_r2_a0.25, TRANSDUCTIVE) on the exp121 T2 stack; 709/5,496 T2 images changed (m1 272, m2 437); T1/T3 images pixel-identical to exp121 | Rank-7 queue item; meets rule 1 (f0 +0.406 z 2.33, f1 +0.254 z 1.63, no negative fold); new target-day evidence, not decode tuning | LB +0.03 to +0.15 | 47.97608 | +0.083 (T2 task Δ +0.249; CV→LB ratio 0.76 vs 2-fold mean +0.330) | **KEEP** — new live base |
| 2026-12-10 | exp192_t2_window_tta via notebook moranzavdi/siclink-identify-self-train-lb-47-976 v9 (renamed `siclink-identify-self-train-lb-48-144` from v10, public from v11; v12 reads the public dataset `moranzavdi/siclink-identify-self-train-data`, pixel-identical output) (zip sha256 3ff0dd10…4083, ref 59626124) | T2 only: EXP168 + EXP182 LDA self-training + test-day window-shift TTA (−2..+2 bins); 852 T2 images changed vs EXP182 (m1 289, m2 563); T1/T3 identical | Rank-9 queue item, approved by M 2026-12-09 20:05 UTC; meets rule 1 (inner-selected pooled +0.378, z 2.74, worst mouse −0.11, no negative fold); supersedes rank 8 | LB +0.03 to +0.10 | 48.14393 | +0.168 (T2 task Δ ≈ +0.50; CV→LB ≈ 0.68 vs EXP182+EXP192 CV ≈ +0.74) | **KEEP** — new live base |
