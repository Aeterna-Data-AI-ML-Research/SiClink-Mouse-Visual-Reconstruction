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

## EXP198 s7 submission decision

- Candidate `submissions/exp198_s7/kaggle_submission.zip`, SHA-256 `5fce62ae05a49d31c47d2785022a8562966aa79928b68a105a936af56b4cc46f`. Reused five EXP192 full-fit seeds and refit seeds 5 and 6 on the four labeled training days. Kept EXP192's five timing shifts and decode. Changed 411 Task 2 predictions (143 mice1, 268 mice2). Task 1 and Task 3 CSV payloads are byte-identical to EXP192, and all 30,200 IDs and decoded images passed verification.
- Outer Task 2 OCF versus EXP192 was +0.099 on fold 0 and +0.156 on fold 1, pooled +0.128 (z=1.18). A one-for-one transfer would give about +0.043 on the leaderboard. The user authorized a one-time exception to the refit gate on December 12, 2026 (Asia/Jerusalem).
- If flat or down, the additional seeds did not improve public Task 2. EXP192 remains the locked fallback.
- Kaggle accepted submission `59720844` on December 12, 2026 at 00:51 Asia/Jerusalem (December 11 at 22:51 UTC). Public score **48.07084** (-0.07309 versus EXP192), implying **-0.21927 Task 2 OCF**. The 411 changed Task 2 rows averaged -2.93 OCF versus EXP192. CV-to-leaderboard Task 2 transfer was approximately -1.71. **Keep EXP192 locked.**

## EXP232 Task 1 verification · 2026-12-20 UTC

The user authorized one verification submission conditional on an increase. EXP232 changes only Task 1 of EXP192 (48.14393). The 59.31402 public rebuild stays separate. The candidate uses the disclosed set of 300 plus 40 characters, team L79 and recovered EXP84-v4 bag, 1.5 times calibrated FAB CNN evidence, temperature 0.12 and Source Han Sans SC output. TRANSDUCTIVE. The recovered control reproduced 2,559 of 2,720 original choices. The other two tasks match all 27,480 EXP192 payloads exactly.

Both complete four-repeat folds passed against the matched shipped Task 1 decoder. Fold 4 gained 5.102 OCF (z 9.17) and Fold 5 gained 5.894 (z 9.70). Each mouse gained on each fold. The historical fold-0 selection gained 5.244. The known-gallery folds cannot measure the public 40-character hypothesis. A one-to-one transfer of the two-fold mean alone implies approximately 49.98 overall. A flat or lower result would reject transfer of this combination. The public split-half diagnostics are unlabeled.

All 14 package checks passed for submissions/exp232_t1_gallery_cnn/kaggle_submission.zip, SHA-256 aa131abdd507d257f098632b1b2d33fa065229e5ca78c3fac2cd7a13669adf23. The package changes 1,893 Task 1 images and no other task. EXP192 stays locked.

**KEEP · EXP232** scored **54.68264** on Kaggle (entry 60157061, submitted 2026-12-20 08:25:41 UTC). The measured gain is **+6.53871 LB** versus team-built EXP192. The unchanged Tasks 2 and 3 imply **+19.61613 Task 1 OCF** within leaderboard rounding. The public score change is 3.57 times the known-gallery CV-based projection. The held-out folds could not measure correction of the public gallery. Of 1,893 pixel changes, 849 switched identity and 1,044 kept identity but changed rendering. The read does not isolate each component. The separate 59.31402 public rebuild remains ahead by 4.63138. Use EXP232 for future team-model comparisons and keep EXP192 as the immutable fallback. No additional submission today.

## EXP243 Task 3 grayscale verification · 2026-12-21 UTC

**SUBMITTED · 60189852** · Kaggle accepted EXP243 at 2026-12-21 00:06:15.313 UTC. EXP232 remains locked at 54.68264 (60157061). The separate public rebuild at 59.31402 remains outside this team-built model comparison.

TRANSDUCTIVE. EXP243 uses 64 shared grayscale images optimized with the differentiable OCF forward pass, plus a learned choice between that policy and a calibrated CNN ensemble. The inner Task 3 OCF gains were +0.670 and +0.717. Full outer folds improved by +0.471 and +0.530 against exp70 (glyph z 5.11 and 6.27). Both mice improved on both folds. Accounting for the 2,068 overlapping glyphs gives a paired interval of +0.367 to +0.632 for the mean gain of +0.500291. The gate added +0.144 over EXP242, with greater uncertainty than the grayscale effect. Full transfer suggests 54.84940. A flat or lower result would reject transfer of the combined policy and retain EXP232. This single comparison cannot identify which component failed.

All 14 checks passed for 30,200 rows. Task 1 and Task 2 have identical payloads to EXP232. Task 3 changes 12,606 images, including 7,850 with intermediate grayscale values. See [the report](../runs/exp241_245/REPORT.md).

- File `submissions/exp243_t3_exact_gray/kaggle_submission.zip`
- SHA-256 `d3401ceb59a26e16b6a1dcc31287d9c94d65aed05a3003c408f81e0b5c5f359a`

The verified hash and open UTC slot were confirmed before upload. The original CLI environment was unavailable, so the installed Kaggle CLI 2.2.4 was used after confirming the account’s prior entries. One upload used the December 21 slot.

**KEEP · EXP243** scored **54.98614** on Kaggle (entry 60189852, status COMPLETE). This is **+0.30350** over EXP232. With Tasks 1 and 2 byte-identical, the implied Task 3 gain is **+0.91050 OCF**, subject to score rounding. That is **1.82×** the two-fold projection of +0.500291 OCF. The gain covers the combined grayscale and learned gate change. Use EXP243 as the new team-built comparison point and keep EXP232 locked.

## EXP252 new Task 3 on the v10 rebuild · 2026-12-23 UTC

The user approved one submission of this package on December 23, 2026. `ALLOW_KAGGLE_SUBMIT` stays False for everything else.

Base: the public v10 rebuild submitted 2026-12-22 (entry 60288940, 63.03739). Tasks 1 and 2 are the published v10 images (CC BY 4.0), pixels unchanged. Only Task 3 changes, all 21,984 images. TRANSDUCTIVE.

New Task 3: EXP70, the CNN likelihoods, three NeuroCLIP seeds and two CrossMouse seeds (Apache-2.0 v10 code, trained here), with the v10 images as weak extra evidence. A small network turns each posterior into the output image.

Local evidence, held-out repeat 3, 21,984 trials, exact OCF: 26.284 (mouse 1 29.238, mouse 2 23.330). The v10 author reports 25.643 for the live Task 3; we cannot rerun that number. The two-fold gate against EXP70 passed with the official scorer: 22.411 to 24.307, +1.896, z 16.3. The packaged version also uses models trained on all four repeats and the v10 images, which held-out trials cannot score.

Expected public LB: 63.3 to 63.6. A flat or lower result would mean the author's Task 3 is stronger on the test trials than their reported validation suggests; v10 then stays the best package.

Not eligible as a reproducible team entry: Tasks 1 and 2 reuse another team's predictions.

- File `submissions/exp252_v10_t3new/kaggle_submission.zip` in the worktree `wt-o3q3w6`
- SHA-256 `5a76527cee4cca9daef98f4f73bb7dd30454d5d1656f3b7e351eb8d5470c9e97`
- Report `reports/exp252_task3_neuroclip_generator_2026-12-23.md` in the same worktree

**KEEP · EXP252** scored **63.18019** on Kaggle (entry 60327705, submitted 2026-12-23 09:44:33 UTC, status COMPLETE). This is **+0.14280** over the v10 rebuild (63.03739). Tasks 1 and 2 are pixel-identical, so the implied Task 3 gain is **+0.428 OCF**, subject to score rounding. The result is **below the expected 63.3 to 63.6**. Local held-out scores suggested +0.64 for our decoders alone against the author's reported 25.643, so the transfer was at most 0.67 times, not the 1.28 times used for the forecast. Do not apply the author's validation-to-LB ratio to comparisons against their reported numbers.

Leaderboard at 2026-12-23 09:57 UTC: 97.46 / 96.50 / 95.36 / 94.83 / 90.52 at the top, ten teams above 80. On 2026-12-22 the top four were 92.16 / 77.15 / 74.65 / 70.49.

## EXP252 from the private notebook · planned for 2026-12-24 00:00 UTC

**NOT SUBMITTED.** Superseded on December 24 by EXP256 + EXP257 below, which uses the same day's slot.

The user asked on December 23, 2026 that the next submission be made from the notebook only, so that the notebook itself gets a score.

Source: version 1 of the private notebook `moranzavdi/siclink-task-3-fusion-generator-lb-63-180`, output `submission.csv`. Inputs: competition data, private dataset `moranzavdi/siclink-task3-fusion-inputs`, public dataset `shipeixing/siclink-v10-lb63-03739-open-solution`. Kaggle CPU, 661 s, no internet.

Change vs entry 60327705 (63.18019): none intended. Tasks 1 and 2 are pixel-identical. Task 3 has 99.48% identical pixels; 6 of 21,984 images differ visibly because two characters were nearly tied. Pixel SHA-256 `f46fe66b69bc0a4c61cbc5bb227dcf207154b6ecd2f6e7a2d150dab00ef31f52`.

Expected public LB: 63.18, within about 0.01. This slot confirms the notebook and is not meant to raise the score. A larger difference would mean the notebook does not reproduce the package.

## EXP256 + EXP257 from the private notebook · planned for 2026-12-24, about 17:00 UTC

The user asked on December 24, 2026 for this submission at 19:00 Israel time, made from the notebook only so that the notebook gets the score, and for a package that complies with the competition rules.

Source: version 4 of the private notebook `moranzavdi/siclink-task-3-fusion-generator-lb-63-180` (versions 2 and 3 were not submitted: 2 failed on a file path, 3 lacked the full credits; the images are the same), output `submission.csv`. Inputs: competition data and version 2 of the private dataset `moranzavdi/siclink-task3-fusion-inputs`. No v10 input any more.

Change vs entry 60327705 (63.18019): all three tasks are new.

| Task | New answers | Local evidence |
|---|---|---|
| 1 | EXP257: the 340 unseen characters and all groups from our own models, no outside predictions | Control finds 39-40 of 40 hidden characters. 98.1% of the images equal the v10 images used before |
| 2 | EXP256: groups named through the recovered presentation order | Rehearsal on labelled sessions: 100% right (mouse 1), 95% (mouse 2). Claimed certainty 0.997 and 0.947 |
| 3 | EXP256: trials matched to the gap their character has left, second refinement round | 4,392 hidden trials, official scorer: 72.57 (mouse 1 88.9, mouse 2 56.3), was 25.4 without the order |

TRANSDUCTIVE: the order is inferred from all released recordings, which the hosts permit (thread 770969). On December 24 they added that only the spike recordings may be used for it and that everything must be reproducible (thread 772036). The order code reads spikes and training labels only. The hosts also announced a review of recent high scores (thread 771660, December 22), still open.

Local pixel SHA-256 `dc278d82308359d12be8105c401f0d3461566cd4121a261e7b7d28e7e6a83b38`. Kaggle's CPU rounds a few gray levels differently, so the hash there may differ.

Expected: Task 1 about 97, Task 2 about 98, Task 3 about 73, together about 89 (plausible range 86 to 91). A result far below that would mean the rehearsal does not carry over to the real test trials. It would show in Task 3 first.

**KEEP · EXP256 + EXP257** scored **91.54087** on Kaggle (entry 60402933, submitted 2026-12-24 16:41:06 UTC from notebook version 4, status COMPLETE). This is **+28.36068** over entry 60327705. The sum of the three tasks is 274.62.
If Tasks 1 and 2 are near 97 and 98 as expected, Task 3 is near 80, above the 72.6 of the rehearsal. A likely reason: the rehearsal hides a fifth of the known trials, so its neighbours are less often known than in the real data. The split between tasks is not measured.
Output pixel SHA-256 on Kaggle: `14364f2b901abbea0b051ac10f540c5a73a213e6c6ab39b0e9e6ec37d4b04a65`. The best teams stood at 98.2 to 98.5 at that time.

Public release, December 24, 2026, at the user's request: the notebook is public as `moranzavdi/siclink-presentation-order-lb-91-54` (it was `siclink-task-3-fusion-generator-lb-63-180`; version 4 holds the score, version 6 is the public run and matches the submitted package). It now reads the public dataset `moranzavdi/siclink-presentation-order-data`, which contains no competition pictures. Nothing was submitted by this.

## EXP256-261, four tasks, from the same notebook as on December 24 · planned for 2026-12-25, before 24:00 UTC

**Submitted** 2026-12-25 19:04:26 UTC from notebook version 7 with the user's go-ahead, entry 60458602. First file with all four tasks (30,800 rows).

Source: **version 7** of the notebook of December 24 (the user wants the same notebook, made it private and asked for a new title; address now `moranzavdi/siclink-all-four-tasks-presentation-order`), output `submission.csv`. Inputs: competition data and the private dataset `moranzavdi/siclink-four-tasks-data`. The public dataset of the 91.54 version is unchanged. A private test copy (`siclink-presentation-order-novel-glyphs`) gave the same pixels on Kaggle as on the Mac. Kaggle CPU, no internet. Local build: `scripts/exp256_order_v2/build4.sh`.

Change vs entry 60402933 (91.54087):

| Task | New answers | Local evidence |
|---|---|---|
| 1 | EXP259: groups of all recordings joined by the shared order of the Task 1 block, 340 names assigned at once from three models | 98.4% of the images unchanged. Control: all 300 known characters found again when hidden |
| 2 | As before; every answer is a plain character now | 97.8% of the images unchanged |
| 3 | Decodes `f5` (mouse 1) and `f4` (mouse 2): recurrent networks that predict spikes, belief propagation, second training stage | 4,392 hidden trials, official scorer: 93.5 / 69.3, mean 81.4 (submitted version: 88.9 / 56.2, mean 72.6) |
| 4 | EXP260: 600 drawings with the best expected score, learned from training trials only | 343 characters kept out, 5 repeats, official scorer: about 38 / 30.5 |

Local pixel SHA-256 `4e0f8f1575cccef8b06125e639992d019fa42459ca105ee755249451a8b75fb6` (Kaggle gave the same for version 7, 22 s). Official converter `--check`: passed, 30,800 rows. Forum read again on December 25 at 20:44 Israel time: nothing new.

TRANSDUCTIVE for Tasks 1 to 3 only (order and learning from unlabelled test recordings, permitted by the hosts in threads 770969, 771660, 772036). Task 4 uses no order and no test recording for learning.

Expected: Tasks 1 to 3 about 94 (91.5 plus about 3 from Task 3), Task 4 +15 to +19, together 109 to 113. A result below 105 would mean that the Task 4 shapes are less like characters than our test assumes.

**KEEP · EXP256-261, four tasks** scored **110.87374** on Kaggle (entry 60458602, submitted 2026-12-25 19:04:26 UTC from notebook version 7, status COMPLETE). This is **+19.33287** over entry 60402933, within the expected 109 to 113. Rank 8 at 21:07 Israel time; above us 117.30, 114.58, 112.94, 112.74, 111.68, 111.50, 111.48.
Kaggle shows only the total. If Tasks 1 to 3 are near 94 as expected, Task 4 is near 34 (local test: 38 / 30.5, mean 34). The split is not measured.

**Notebook and dataset made public on December 25, 21:14 Israel time, at the user's request.** Notebook `moranzavdi/siclink-all-four-tasks-lb-110-87` (the same notebook, id 154343463; version 9, same pixel SHA-256 as the submitted version 7), dataset `moranzavdi/siclink-four-tasks-data`. The score belongs to version 7. No submission was made with version 8 or 9.

## EXP262, new Task 4 drawings, from a separate private notebook · submitted 2026-12-26, 21:30 UTC (23:30 Israel time) · **LB 111.71380**

**Submitted: entry 60518034, 2026-12-26 21:30:04 UTC, public score 111.71380 (+0.84006 against 60458602). Only Task 4 changed, so Task 4 rose by 1.68 points; expected had been +2 to +5.** Go-ahead given by the user on December 26 at about 20:55 Israel time ("you may publish , publish not using the public notebook . leave the public notebook public with same score . instead of publish at 22:00 , publish at 23:30"): one submission, at 23:30. Entry and score are added below afterwards.

Source: private notebook `moranzavdi/siclink-private-entry` version 1 (finished December 26, 20:56), output `submission.csv`, inputs: competition data and the private dataset `moranzavdi/siclink-tasks-private-inputs`; made by `scripts/exp256_order_v2/private8.sh`. Its output on Kaggle was downloaded and is identical to the local file. The public notebook `moranzavdi/siclink-all-four-tasks-lb-110-87` and its public dataset are not touched and keep their 110.87. Local build: `scripts/exp256_order_v2/build4.sh` with `runs/exp260_task4/final_mice{1,2}_k.npz`.

Change vs entry 60458602 (110.87374):

| Task | New answers | Local evidence |
|---|---|---|
| 1, 2, 3 | **None.** Pixel for pixel the file of December 25 (`verify4.py` against Kaggle's output of version 7: 100.00% of 2,720 / 5,496 / 21,984 images equal) | So the change of the score measures Task 4 alone: change of Task 4 = 2 x change of the leaderboard score |
| 4 | EXP262, drawings `k`: all 600 changed. Wider practice set (about 1,040,000 images, 24 further sorts of signs, all drawn centred like the hosts' pictures), extra evidence from the measured response (regression and matching networks), the official alignment inside the drawing step, 300 steps, two starts | 343 characters kept out, 5 repeats, official scorer: 38.9 / 30.2 (settings chosen on other characters). On 344 fresh characters the settings of December 25 gave 35.1 / 27.9 and the new drawing step 37.4 / 30.9. Checks of the 600 drawings (`checkfinal.py`): all different, none empty, ink .175 / .176, 16 equal a training character and 8 a Task 1 character |

Local pixel SHA-256 `3020b735db0e4aaaceb40f95cb3a37b5c7126c96e37f739c57ef25c81a5175e9`. Official converter `--check`: passed, 30,800 rows.
Forum read again on December 26 at 16:45 Israel time: nothing new for Task 4; the hosts' permission to learn from unlabelled test recordings still names Tasks 1 to 3 only (threads 770969, 771660, 772036).

TRANSDUCTIVE for Tasks 1 to 3 only, as on December 25. Task 4: training trials only for every model and setting; the test recordings were looked at for diagnosis (kinds of shapes), and one diagnosis led to the wider practice set, whose weights were fixed beforehand.

Expected: +2 to +5 Task 4 points, so **about 112 to 113** (110.87 + 1 to 2.5). A result below 110.9 would mean that the wider practice set or the extra evidence does not carry over from real characters to the new shapes.

Tried on December 26 and NOT in this file, because nothing gained (details in `reports/exp262_after_110_2026-12-25.md`, worktree wt-o3q3w6): a model of composed signs for Task 4; for Task 3 a likelihood with shared gain, spike history and coupling, limits on bursts.

## EXP263-264 (Task 3) and EXP262 second practice set (Task 4), from the private notebook · submitted 2026-12-27, 18:37 UTC (20:37 Israel time) · **LB 115.04242**

**Go-ahead given by the user on December 27 at about 20:32 Israel time (18:32 UTC): "submit what we have to get score and stop all work."** One submission, the package built and checked at 15:12 (`out8`). Entry number and score are added below afterwards.

**Submitted: entry 60573249, 2026-12-27 18:37:06 UTC, from private notebook version 2, public score 115.04242 (+3.32862 against 60518034), status COMPLETE.** Above the expected range (112.8 to 114.5). Rank 23 of 703 at 20:40 Israel time (22 teams above; top 127.62, 125.02, 122.16).
The first push of the notebook at 20:34 was refused ("Maximum batch CPU session count of 5 reached": five notebooks of another project of the user were running; not touched). The user chose a direct upload of the file as the way out ("Upload directly"); before that was done a retry got a free slot, version 2 ran (COMPLETE at 20:36), its output was downloaded and is pixel for pixel the local file (`verify4.py`: 100.00% of 2,720 / 5,496 / 21,984 / 600, same SHA-256), so the entry was made from the notebook as on the days before, which is what the direct upload was a stand-in for. Private pair still private (404 without login), public pair unchanged (200).
The split of the gain is not measured: Kaggle shows only the total. Expected had been about +.5 from Task 3 and +1.2 to +1.8 from Task 4; the result is +3.33.

Source: private notebook `moranzavdi/siclink-private-entry` (new version, made by `scripts/exp256_order_v2/private12.sh`), output `submission.csv`, inputs: competition data and the private dataset `moranzavdi/siclink-tasks-private-inputs`. Its output on Kaggle is downloaded and compared with the local file before the submission (`verify4.py`). The public notebook `moranzavdi/siclink-all-four-tasks-lb-110-87` and its public dataset are not touched and keep their 110.87. Local build: `scripts/exp256_order_v2/build8.sh final_mice1_q.npz,final_mice2_s.npz`.

Change vs entry 60518034 (111.71380):

| Task | New answers | Local evidence |
|---|---|---|
| 1, 2 | None (identical to the file of December 26) | - |
| 3 | EXP263 (cut trials follow a clock inside the matching) and EXP264 (state clues, rescored networks; decodes f5y / f4y) | held-out Task 3 82.17 -> 83.34 (state clues), clock +.73 before that; details in `reports/exp262_after_110_2026-12-25.md` and the memory notes of EXP263 / EXP264 |
| 4 | New drawings: mouse 1 `final_mice1_q.npz` (belief r4), mouse 2 `final_mice2_s.npz` (belief r6, added kinds at eight times the weight). Practice set of about 1,966,000 images (856,000 added: broad families, building programs, 477,000 stroke pictures, rare Unicode characters by Plangothic, OFL) | 343 measured check characters, near relatives out, official scorer: +2.44 +- .41 (mouse 1) and +1.16 +- .21 (mouse 2) against the set of December 26; mouse 2 weights +2.27 +- .34 and +1.00 +- .27 on top. All 600 drawings different, none equals a training or Task 1 character, ink .160 |

Local pixel SHA-256 `ee2d84a30e213e56a19b2b502937b6094801304883abc3b7658df696c4d843c7`, 30,800 rows (2,720 / 5,496 / 21,984 / 600), all images 64 x 64 mode L, rechecked December 27 at 20:33 Israel time.
Forum read again on December 27 at about 18:48 Israel time: nothing new; the user's question to the hosts (may we learn from the unlabelled Task 4 recordings) has no answer.

TRANSDUCTIVE for Tasks 1 to 3 only, as before (threads 770969, 771660, 772036). Task 4: training trials only for every model, set and weight; the Task 4 test recordings were looked at for diagnosis only (EXP265, EXP266), and nothing of those diagnoses is in this file.

Expected: **about 113.6 (112.8 to 114.5)**: Task 3 about +.4 to +.6 on the leaderboard, Task 4 about +2.5 to +3.5 points = +1.2 to +1.8. A result below 112 would mean that the gains measured on real characters do not carry over to the new shapes, as on December 26.
