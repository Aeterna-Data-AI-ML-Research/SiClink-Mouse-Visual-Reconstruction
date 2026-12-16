# fab/ research log

Follow-up to EXP228 (whitened V1 CNN encoder). Local Mac only, no cloud GPU, no Kaggle submit
(`ALLOW_KAGGLE_SUBMIT=False`, `NO_SUBMIT=True`). Outputs under `fab/runs/` (gitignored).

## What EXP228 established (Fold 0)

| Finding | Evidence |
|---|---|
| The CNN is a real new encoder for unseen glyphs | Unseen-340 FEV 0.578 / 0.595 vs matched 5-bin KRR 0.348 / 0.392 |
| Standalone it beats the owned Task 1 engine | Task 1, sessions 1–3: short run 49.67, long run (EXP228B "Pure") 49.91 vs EXP79 47.03 |
| Its Task 1 evidence is the least redundant with the owned stack | Logit correlation with owned evidence: Task 1 0.66–0.72, Task 2 0.68–0.79, Task 3 0.92–0.97 |
| Standalone it loses on Task 2 and Task 3 | Task 2 29.4 vs 41.6; Task 3 22.0 vs 22.7 |

So the lever is fusion into the owned Task 1 evidence first, Task 2 second; Task 3 is near-redundant.

## FAB-01 — Task 1: EXP79 evidence + CNN evidence

Recorded before the run.

- **Hypothesis.** `L = L79 + alpha * rescaled(L_cnn)`, decoded exactly as shipped (Sinkhorn posterior
  tau 0.22, forest-utility MBR), beats EXP79 alone on the 340 Fold-0 unseen glyphs.
- **Rationale.** Two encoders of similar standalone strength with logit correlation about 0.7.
  The structural finding in `docs/research_status_lb4789.md` says gains need new primary evidence;
  this is one. Not previously tested: no earlier Task 1 arm had a second encoder at parity.
- **Expected impact.** +2 to +5 Task 1 OCF on Fold 0, i.e. +0.7 to +1.7 equal-mean if it transfers.
- **Cost.** CPU: two EXP79 replays and exact scoring of about 2,040 rows per arm, roughly 10 min.
  MPS: inference only for four cached proxy checkpoints. No training, no Codex.
- **Assets.** EXP79 archive `runs/exp79_font_raster/high_resolution/fold0.npz`; EXP228 checkpoints and
  templates in `runs/exp228_whitened_v1_cnn/`; exp40 forest `runs/exp40_expected_utility/forest_f0.npz`.
- **Selection.** One parameter, `alpha` in {0, .25, .5, .75, 1, 1.5, 2, 3}. Chosen on an inner split:
  the 340 proxy glyphs (seen glyphs the proxy CNNs never trained on) play the unseen role, EXP79 is
  refit on the other 2,068, queries are repeats 0–2 of sessions 1–3, CNN calibration is cross-fitted
  by halves. Criterion: forest expected utility of the decision. Repeat 3 and session 4 are not read.
- **Outer read.** Once, at the selected alpha. `alpha = 0` must reproduce the archived EXP79 decisions.
- **Success.** Delta >= +0.30 OCF (mean of the two mice), paired glyph bootstrap z >= 2.5, neither mouse
  negative, and shuffled-CNN control delta <= +0.10. A pass is Fold 0 only: packaging still needs a
  second fold.
- **Declared extra arms (no selection on them).** CNN alone under the shipped decode; the same alpha
  applied to the long-run CNN logits from EXP228B and to both CNNs together; the full alpha grid on
  the outer glyphs as a diagnostic.

Run: `python -B -m fab.fab01_t1_fusion anchor cnn fuse`

### FAB-01 result, fold 0 (2026-12-16 02:30 Asia/Jerusalem) — PASS

Inner selection: `alpha* = 1.0`, inner forest-utility gain +4.35 (mice1 +5.9, mice2 +2.8).
Outer, 340 unseen glyphs x 3 sessions x 2 mice = 2,040 queries, official exact PNG OCF, every arm
scored with the binarized true glyph of the chosen identity:

| Arm | mice1 | mice2 | mean | top-1 % (m1 / m2) | delta vs EXP79 | z |
|---|---:|---:|---:|---|---:|---:|
| EXP79 (owned; decisions identical to the archive) | 55.039 | 40.020 | 47.529 | 42.8 / 25.9 | — | — |
| **Fused, alpha 1.0 (the single selected read)** | **61.377** | **45.673** | **53.525** | 50.9 / 33.6 | **+5.996** | **9.71** |
| CNN alone, shipped decode | 57.034 | 41.811 | 49.423 | 46.3 / 29.7 | +1.894 | 1.87 |
| Control: CNN columns shuffled, alpha 1.0 | 33.114 | 26.818 | 29.966 | 17.1 / 11.2 | −17.563 | −16.02 |
| Transfer: long-run CNN (EXP228B), alpha 1.0 | 61.691 | 43.573 | 52.632 | 52.0 / 30.3 | +5.102 | 7.24 |
| Transfer: both CNNs, alpha 1.0 | 62.593 | 45.113 | 53.853 | 52.0 / 32.4 | +6.324 | 9.60 |

95% interval of the fused gain is in `fab/runs/fab01_t1_fusion/f0/REPORT_fab01.json`. All four gate
conditions hold. Outer alpha grid (diagnostic only, not used): +2.49, +4.28, +5.27, [+6.00], +6.73,
+7.06, +7.43 for alpha .25 … 3 — the outer glyphs would have taken a larger weight than the inner
split chose, so alpha 1.0 is not a tuned-to-outer value.

## FAB-01b — second-fold confirmation (recorded before the run)

- **Hypothesis.** The fold-0 gain is not specific to that glyph group or to held-out session 4.
- **Protocol.** Fold 1 (340 different unseen glyphs, sessions 1, 2, 4; session 3 untouched). EXP228
  encoders retrained for this fold with the committed script, same schedule and seeds (2 proxy x 10
  epochs, 3 full x 12 epochs per mouse, 698,715 / 597,355 params, full 2,408-glyph fold). `alpha`
  frozen at 1.0. Nothing is selected on fold 1; the inner table is printed as a diagnostic only.
- **Expected impact.** +3 to +6 Task 1 OCF. **Cost.** About 20 min of local MPS training plus 5 min CPU.
- **Success.** Delta >= +0.30, z >= 2.5, neither mouse negative, shuffled control <= +0.10.

Run: `FAB_FOLD=1 python -B -m fab.fab01_t1_fusion anchor train cnn fuse`

### FAB-01b result, fold 1 (2026-12-16 02:47 Asia/Jerusalem) — PASS

EXP79 replay decisions identical to the fold-1 archive. Alpha frozen at 1.0 (fold 1's own inner split
would also have picked 1.0). Training took 11 min on MPS; losses decreased for all ten models.

| Arm | mice1 | mice2 | mean | top-1 % (m1 / m2) | delta vs EXP79 | z |
|---|---:|---:|---:|---|---:|---:|
| EXP79 | 67.995 | 43.723 | 55.859 | 57.5 / 28.0 | — | — |
| **Fused, alpha 1.0** | **75.169** | **46.985** | **61.077** | 67.3 / 33.5 | **+5.218** | **9.40** |
| CNN alone | 71.332 | 42.181 | 56.757 | 60.6 / 28.6 | +0.897 | 1.02 |
| Control: CNN columns shuffled | 33.656 | 28.211 | 30.933 | 16.8 / 10.2 | −24.926 | −20.44 |

Two folds, two different glyph groups and held-out sessions: +6.00 (z 9.7) and +5.22 (z 9.4) over
EXP79. This is a statement about EXP79, not about the shipped decoder — see FAB-02.

## FAB-02 — the same CNN evidence against the *shipped* Task 1 decoder (recorded before any run)

FAB-01 measures the gain over EXP79 alone at tau 0.22 with an ideal gallery. That is not what is on
the leaderboard. The live Task 1 is `Arm_B_iso`: EXP79-family logits already mixed with the EXP84
forward-model twin (weight 0.5 for mice1, 0.1 for mice2), decoded per block at per-mouse tau
(0.16 / 0.12), rendered-font gallery, exp44 forests. EXP149c lost exactly this way: a gain measured
against tau 0.22 vanished against the shipped decoder (EXP149d). So FAB-01 cannot justify a package;
this test can.

- **Hypothesis.** The EXP228 CNN adds identity evidence that the shipped mix does not already hold,
  most plausibly for mice2 where the twin has weight 0.1.
- **Base.** `scripts.run_exp149c_t1_shrink.load_fold` (cached shipped block logits, the repo's own
  parity-checked loader), `posterior(L, tau_mouse)`, MBR with the fold's forest, exact official OCF of
  the rendered glyph of the chosen identity against the true image (`siclink.exp99_t1_cal.audit.exact`).
- **Candidate.** `L + alpha * rowz(CNN LL) * L.rowstd`, same decode. One free parameter.
- **Inner (selection).** Fold 0, the three train-session blocks per mouse (the fold-0 CNN has no
  readout for session 4), exp40 forest — the same inner stage EXP149c used. `alpha*` = best mean exact
  OCF on the FAB-01 grid; `alpha* = 0` is a kill with no outer read and no training.
- **Outer (single read each).** Folds 4 and 5 (340 unseen glyphs each, all four sessions, exp44
  forests, as shipped). CNN retrained per fold on the fold's 2,408 seen glyphs, four sessions, four
  repeats, same architecture, seeds and epochs (2 proxy x 10, 3 full x 12 per mouse; proxy glyph split
  rng 22800); only the per-session readout grows from three sessions to four. `alpha*` frozen.
- **Success.** On both folds: delta >= +0.30, glyph-paired bootstrap z >= 2.5, each mouse >= -0.15
  (house rule), shuffled-column control <= +0.10. Anything less is a kill for this lane.
- **Expected impact.** +0.5 to +2.5 Task 1 OCF (a third of that on the leaderboard); much less than
  FAB-01 because the shipped base already contains a forward-model twin.
- **Cost.** Inner: CPU, a few minutes. Outer: about 35 min of local MPS per fold. No cloud.
- **Not already rejected.** No earlier Task 1 test fused an independently trained whitened-loss CNN
  likelihood into `Arm_B_iso`; EXP185–189, 149c/d, 195c changed self-training, utility, render, window.

Run: `python -B -m fab.fab02_t1_shipped_fusion inner`, then per fold
`FAB_FOLD=4 python -B -m fab.fab02_t1_shipped_fusion train cnn outer`.

### FAB-02 result (2026-12-16 03:14 Asia/Jerusalem) — PASS_BOTH_FOLDS

Inner (fold 0, sessions 1–3, selection stage, optimistic by construction): `alpha* = 1.5`,
51.841 → 57.085. The four-block shipped base reproduces EXP149d (52.007).

Outer, single read per fold at alpha 1.5, 340 glyphs x 4 sessions x 2 mice = 2,720 queries per fold,
shipped per-mouse tau, exp44 forests, exact official OCF of the rendered glyph against the true image.
The shipped base reproduces EXP149d on both folds (62.262 / 61.199).

| Fold | Arm | mice1 | mice2 | mean | top-1 % (m1 / m2) | delta vs shipped | z |
|---|---|---:|---:|---:|---|---:|---:|
| 4 | Shipped `Arm_B_iso` | 74.528 | 49.996 | 62.262 | 53.9 / 20.9 | — | — |
| 4 | **Shipped + CNN, alpha 1.5** | **77.521** | **55.226** | **66.374** | 63.3 / 35.4 | **+4.112** | **7.22** |
| 4 | CNN alone | 70.984 | 48.340 | 59.662 | 56.9 / 33.7 | −2.600 | −3.38 |
| 4 | Control: CNN columns shuffled | 20.827 | 18.767 | 19.797 | 8.1 / 5.7 | −42.465 | −36.66 |
| 5 | Shipped `Arm_B_iso` | 72.427 | 49.970 | 61.199 | 49.4 / 22.0 | — | — |
| 5 | **Shipped + CNN, alpha 1.5** | **77.296** | **54.890** | **66.093** | 61.6 / 35.0 | **+4.894** | **8.66** |
| 5 | CNN alone | 72.700 | 49.159 | 60.929 | 57.9 / 33.6 | −0.270 | −0.33 |
| 5 | Control: CNN columns shuffled | 22.378 | 20.760 | 21.569 | 9.9 / 6.6 | −39.630 | −33.46 |

Both folds clear every condition (delta >= +0.30, z >= 2.5, each mouse >= −0.15, control <= +0.10).

## FAB-02b — font-render input for the unseen glyphs (recorded before the run)

In FAB-02 the CNN templates of the 340 unseen glyphs were computed from their true dataset images
(grayscale, 26 % intermediate pixels). On Kaggle Task 1 those images do not exist: a package can
only feed the CNN the font render of each candidate code. The render differs from the binarized
true image by about 3 pixels per glyph, and it is binary where the CNN was trained on grayscale.

- **Test.** Same checkpoints, same calibration, same frozen alpha 1.5, folds 4 and 5. Only the CNN
  input for the unseen glyphs changes: `audit.hi_res(codes)` (the binary 64x64 render the shipped
  package submits) instead of the true image. One arm, no tuning, no retraining.
- **Reading.** Delta >= +0.30 and z >= 2.5 on both folds means the gain survives the packaging
  condition. A large drop means a package needs a render-domain fix first (and its own gated test).
- **Cost.** A few minutes of local MPS inference and CPU scoring.

Run: `FAB_FOLD=4 python -B -m fab.fab02_t1_shipped_fusion render` (and fold 5).

### FAB-02b result (2026-12-16 03:22 Asia/Jerusalem) — gain survives, smaller

| Fold | CNN input for unseen glyphs | Shipped | Shipped + CNN | delta | z | mice1 / mice2 delta | Control delta |
|---|---|---:|---:|---:|---:|---|---:|
| 4 | true image (FAB-02) | 62.262 | 66.374 | +4.112 | 7.22 | +2.99 / +5.23 | −42.47 |
| 4 | **binary font render** | 62.262 | 65.092 | **+2.830** | **5.08** | +1.40 / +4.26 | −41.94 |
| 5 | true image (FAB-02) | 61.199 | 66.093 | +4.894 | 8.66 | +4.87 / +4.92 | −39.63 |
| 5 | **binary font render** | 61.199 | 64.584 | **+3.385** | **5.86** | +2.95 / +3.82 | −39.55 |

The render costs about 1.3 to 1.5 OCF of the gain, mostly on mice1. Both folds still clear the gate
with the render input. The packageable estimate is therefore **+2.8 to +3.4 Task 1 OCF** (about
+0.9 to +1.1 on the equal-mean leaderboard score if it transfers), not the +4.1 to +4.9 measured
with true images.

## Standing after FAB-01 / FAB-02 (2026-12-16)

- **Verified local improvement:** Task 1, shipped decoder + EXP228 CNN evidence, two outer folds,
  frozen alpha 1.5, +2.83 / +3.39 with packaging-realistic inputs. No leaderboard evidence yet.
- **Gate for refit and package (2-fold, delta >= +0.30, z >= 2.5): met.** Not executed: refit,
  packaging and submission need the user's go-ahead.
- **What a package needs (not built).** (1) Encoders refit on all 2,748 glyphs, four sessions, four
  repeats per mouse. (2) Calibration pack from proxy models as here. (3) Templates of the public
  candidate codes from their font renders. (4) Public Task 1 queries binned and z-scored exactly as
  training (5 x 42 ms Anscombe counts, train statistics), 20 trials per query (`pack["n"] = 20`).
  (5) Added into the shipped public block logits at alpha 1.5, shipped tau and utility unchanged.
  (6) A parity check that alpha 0 reproduces the live 2,720 Task 1 rows before anything is zipped.
- **Risks not measured here.** Validation queries average 4 trials, Kaggle queries 20: the shipped
  logits sharpen with more trials and the best weight may differ (alpha stays frozen; the outer
  diagnostic grid in FAB-01 was flat-to-rising above the chosen value, so the choice is not
  fragile). Public test trials may sit at a different point of the session than training trials.
  The 340-candidate gallery per block is assumed, as in the shipped decoder.
- **Cheap follow-ups, each needing its own entry before running:** render-domain training
  augmentation (train the CNN on binarized or rendered seen glyphs to recover the 1.3–1.5 lost to
  the render); long-run encoders (the 90/120-epoch family fused nearly as well on fold 0 and adding
  both gave +6.32 vs +6.00 over EXP79); Task 2 fusion (correlation with owned evidence 0.68–0.79,
  another agent is working that lane).

## FAB-03 — refit on all 2,748 glyphs and clean-room Task 1 bank (recorded 2026-12-16 03:45, before any run)

User-specified experiment `FAB-03_REFIT2748_CLEANROOM_T1`. No submission, no cloud, no package zip.

- **Refit (gate met by FAB-02 / FAB-02b).** Per mouse: 10 full encoders (seeds 22811..22820, 12
  epochs) on all 2,748 glyphs x 4 sessions x 4 repeats, plus 2 proxy encoders (seeds 22801/22802,
  10 epochs) that hold out 340 glyphs (rng 22800) for the likelihood calibration. `Encoder4`,
  loss, batch, learning rate and TTA exactly as FAB-02. FAB-02 validated a 3-seed ensemble; 10 seeds
  is the user's choice and only lowers ensemble variance. About 30 min of local MPS.
- **Hypothesis under test.** Public Task 1 shows 340 glyphs per block. 300 of them are the
  Level-1 table entries of rank <= 3,048 that are absent from training (EXP227: every training
  glyph is one of the first 3,048 entries, rendered pixel-exactly by Source Han Sans SC v2.005).
  The other 40 are unknown. The shipped bank (`CAND_BITS`) fills them with ranks 3,049..3,088.
  FAB-03 asks whether a better scorer can identify the 40 inside a permissive candidate pool.
- **Scorer.** Shipped Task 1 evidence + 1.5 x CNN evidence (alpha frozen from FAB-02).
- **Pool.** CJK Unified Ideographs U+4E00..U+9FFF, not in the 3,500 Level-1 table, Unihan
  `kTotalStrokes` <= 13 (Unicode licence), pruned by visual half-glyph matching against the 300
  unseen renders. No read of `ids.txt` or of any EXP227 artifact derived from it.
- **Discovery.** Slack-row Sinkhorn per block: 300 sure columns with unit column mass, pool
  columns sharing exactly 40 units of query mass; pooled over the 8 blocks, 300+M -> 300+80 ->
  300+40, iterated to a fixed point.
- **Success (user's rule, fixed in advance).** `T1_CLEANROOM_LOCKED` only if the two mice,
  scored independently, agree on at least 20 of the 40 discovered characters **and** the 10-vs-10
  repeat split-half identity agreement of the fused scorer is higher with the clean-room bank than
  with `CAND_BITS` on both mice. Shuffled-query control must stay <= 1 %.
- **Expected impact.** If the 40 are found: up to 40/340 = 11.8 % of Task 1 queries become
  answerable, plus pixel-exact renders for the 300. If they are not in the pool (EXP227 found the
  two mice agreeing on 1 of 40 with a similar pool), the result is a kill of the pool hypothesis;
  the refit encoders and the Source Han renders of the 300 remain usable.
- **Cost.** 30 min MPS, CPU for renders and scoring. Assets: font (SIL OFL 1.1), character table
  (MIT), Unihan 17.0.0 (Unicode licence), all already on disk.

## FAB-03 step 0 — R=16 pooled read on folds 4 and 5 (`stage_r16`)

Public Task 1 queries have 20 trials; the folds have 4 trials per session. Pooling the four
sessions of a mouse (16 trials per unseen glyph) is the closest validation analogue. Exact PNG OCF,
340 glyphs x 2 mice, fused = shipped + 1.5 x CNN, paired glyph bootstrap z.

| fold | tau | CNN input | shipped | fused | delta | z |
|---|---|---|---|---|---|---|
| 4 | 0.22 | true image | 89.367 | 90.429 | +1.062 | 1.52 |
| 4 | 0.08 | true image | 93.451 | 95.122 | +1.672 | 2.38 |
| 4 | 0.22 | binary render | 89.367 | 90.588 | +1.221 | 1.79 |
| 4 | 0.08 | binary render | 93.451 | 94.607 | +1.156 | 1.64 |
| 5 | 0.22 | true image | 89.801 | 90.965 | +1.163 | 1.69 |
| 5 | 0.08 | true image | 92.141 | 94.982 | +2.842 | 4.24 |
| 5 | 0.22 | binary render | 89.801 | 91.216 | +1.414 | 2.21 |
| 5 | 0.08 | binary render | 92.141 | 95.305 | +3.164 | 5.02 |

Reading: with 16 trials the shipped decoder is already near 90-93, so the fusion gain shrinks from
about +4.5 (4 trials) to about +1.2 at tau 0.22. All eight reads are positive; only two clear
z 2.5. These numbers assume the bank holds the right 340 glyphs. Sharper temperature (0.08) helps
both arms at 16 trials.

## FAB-03 deviations recorded before the discovery run

- **The n=2,748 twin refit is gone.** `.cache_tmp/exp85_refit2748*` (refit `JointTwinV4`
  checkpoints, `public_L79_R20.npz`, `rel_2748_power05.npz`) are dangling links. What survives:
  the fused shipped logits on the shipped bank (`.cache_tmp/exp100_safe/t1_full_logits.npy`,
  `.cache_tmp/exp99_t1_cal/public_exp85_logits.npz`) and the EXP84-v4 fold bag
  (`.cache_tmp/exp84_v4/fold*.pt.bak_vol`).
- **Consequence.** `w_cnn = 0` parity is shown with the surviving shipped logits: they reproduce
  the exp85 archive 2,720/2,720 and the live exp121 package 2,720/2,720. `L79` is recomputed from
  scratch for any bank and reproduces the exp79 archive 2,720/2,720. For new candidates the twin
  term uses the v4 fold bag; on the shipped bank that path agrees with the exp85 archive on
  2,569/2,720 choices (94.4 %). Both banks in the FAB-03 comparison use this same path, and the
  exact shipped logits are reported as an extra reference row.
- **Rectangular bank.** The cross-session self-training step of EXP79 (`refine_unseen`) assumes
  one query per candidate, so discovery over 300+M candidates uses EXP79 without it. Square
  340-banks use the full shipped path.
- **Pool.** 9,336 code points pass the Unihan / table / font filter; the visual half-glyph match
  with a stroke-sum constraint keeps the best 1,500.
- **Four-day agreement.** A direct neural match of the same glyph across days is too weak to act
  as a referee (5 % top-1 on training data with 4-repeat means), so chain agreement is measured
  with the scorer itself: chains are linked with trials 1-10 and judged with trials 11-20.

## FAB-03 result — `T1_CLEANROOM_NOT_LOCKED` (wall 85.1 min)

Gates, all passed: generator pixel-exact on the 2,748 training images (`generator_2748_exact=True`);
`w0_exp85_parity=1.0000` (cached live logits reproduce the exp85 archive and the live exp121 package
2,720/2,720; `L79` recomputed from scratch reproduces the exp79 archive 2,720/2,720);
`row_perm_err=5.2e-05` in query-row-std units with identical choices (raw 0.0214 on logits of
magnitude 1e5, float32 rounding); `zero_gpl_verified=True`.

Discovery over 300 identified + 1,500 pool glyphs, public blocks, 20 trials: the two mice agree on
7/40 orphans with the fused scorer (shipped 4, CNN 4, shuffled-pool control 0-1). Positive control
(40 identified glyphs hidden in the pool): recall 24/40 on mice1, 9/40 on mice2, 14/40 pooled.

| row | m1 10v10 ID% | m2 10v10 ID% | m1 4-day | m2 4-day | m1/m2 340 | orphan40 |
|---|---|---|---|---|---|---|
| CNN_2748_Alone | 56.8 | 37.7 | 72.6 | 50.0 | 41.5 | 4 |
| Shipped_2748 | 56.5 | 37.1 | 80.9 | 25.6 | 21.5 | 4 |
| Fused_FAB03_CAND_BITS | 53.8 | 37.9 | 77.4 | 45.0 | 39.1 | - |
| Fused_FAB03_CleanRoom340 | 61.0 | 42.6 | 79.4 | 48.2 | 41.2 | 7 |
| NegCtrl_Shuffled | 0.3 | 0.4 | 0.0 | 0.0 | 0.6 | 1 |
| Fused_CleanTail340 (extra) | 54.0 | 38.8 | 80.6 | 48.8 | 41.8 | - |
| Shipped, exact refit twin (extra) | 53.8 | 32.9 | 75.0 | 26.8 | 24.4 | - |
| Fused, exact refit twin (extra) | 56.0 | 37.6 | 80.6 | 45.3 | 38.5 | - |

Verdict rule: locked needs `orphan40 >= 20/40` and a 10v10 win over CAND_BITS on both mice. The
10v10 win is there (61.0 vs 53.8, 42.6 vs 37.9) but the 40 glyphs of CleanRoom340 were chosen on
the same queries, so that win is selection-biased, and the orphan agreement is 7/40. Not locked.
Saved bank: the 300 exact renders plus the shipped tail 40 (`CleanTail340`) in
`runs/fab03_t1_cleanroom/task1_cleanroom_2720.npz`; report in `REPORT_fab03.json`.

Side findings:
- The shipped Noto bitmaps score 98.883 OCF against the exact Source Han renders, so exact
  rendering is worth about +0.8 on Task 1 wherever the identity is right.
- Wide universe (3,500 table glyphs + 1,500 pool = 5,000 columns). Share of columns that are
  mutual nearest neighbours of a query in at least 2 of 4 mice1 blocks: identified 300 12.3 %,
  shipped tail-40 5 % (2 columns), table glyphs with 14+ strokes 1.5 %, training glyphs 1.8 %,
  pool 1.1 %. The shipped tail-40 and the compound pool sit at the false-match floor.
- Per-query true-column top-1 among 1,800 candidates is about 33 % (mice1) and 5 % (mice2):
  single-session evidence cannot name an orphan out of a large pool.

## FAB-04 — cross-session pooling of Task 1 posteriors: rejected

Pre-registration. Hypothesis: a mouse's four sessions show the same 340 glyphs; if queries can be
linked across sessions without labels, pooling the four posteriors approaches the oracle (fold 4
top-1 0.71 -> 0.99 mice1, 0.44 -> 0.89 mice2). Expected impact if links are 0.5 accurate: +15 OCF
or more on Task 1. Cost: CPU minutes. Success: exact OCF gain on fold 5 at settings frozen on
fold 4, and a truth-based check with real (not injected) links. Assets: fold evidence, fold CNN.

Method (`fab04_pool.py`): soft links from the correlation of query-mean activity, calibrated so the
mean row maximum equals a stated link accuracy; messages
`log P_s[q,c] + lam * sum_t log(sum_q' W_st[q,q'] P_t[q',c])`, re-balanced each round.

Emulation (`fab04_fold.py`, real fold evidence, real similarity plus injected truth up to a stated
pairwise accuracy, settings frozen on fold 4: 3 rounds, lam 1), exact OCF:

| fold | link accuracy | per-session | pooled | delta | z | oracle |
|---|---|---|---|---|---|---|
| 5 | 0.50 | 64.584 | 83.040 | +18.456 | 20.97 | 95.305 |
| 5 | 0.65 | 64.584 | 89.419 | +24.835 | 26.63 | 95.305 |
| 5 | 0.80 | 64.584 | 93.706 | +29.122 | 28.90 | 95.305 |
| 4 (tuned on) | 0.50 | 65.092 | 83.374 | +18.282 | 20.70 | 94.607 |
| 4 (tuned on) | 0.65 | 65.092 | 89.272 | +24.180 | 25.89 | 94.607 |
| 4 (tuned on) | 0.80 | 65.092 | 93.244 | +28.152 | 27.84 | 94.607 |

Why this does not transfer (`fab04_real_links.py`, truth-based, real links, fold 4):

| world | real link accuracy m1 / m2 | per-session top-1 | best pooled change in top-1 | pooled at lam 1, 3 rounds, stated = true |
|---|---|---|---|---|
| 340 glyphs | 0.075 / 0.050 | 0.710 / 0.441 | +0.004 / +0.004 | -0.121 / -0.027 |
| 80 glyphs | 0.136 / 0.118 | 0.889 / 0.709 | +0.004 / +0.006 | -0.064 / -0.036 |
| 40 glyphs | 0.198 / 0.170 | 0.940 / 0.848 | +0.004 / +0.003 | -0.038 / -0.042 |
| 20 glyphs | 0.272 / 0.198 | 0.988 / 0.912 | -0.001 / +0.002 | -0.034 / -0.017 |
| 10 glyphs | 0.331 / 0.339 | 0.983 / 0.975 | -0.004 / -0.002 | -0.025 / -0.019 |

- Raw-activity links are far weaker than the decoder: with only 10 glyphs they are right 33 % of
  the time while the decoder is right 97 %.
- The share of neural links that equal the decoder-implied link matches the true link accuracy
  within 0.01 in every world (0.066 vs 0.075, 0.133 vs 0.136, 0.192 vs 0.198, 0.272 vs 0.272,
  0.329 vs 0.331 on mice1). Neural links are right almost only where the decoder is already right
  in both sessions, so they carry no new information. The emulation injected truth evenly over
  easy and hard queries; that is where its gain came from.
- Links from the evidence profile (correlation of log-posterior rows) reach 0.198 / 0.143 and
  still lower top-1 (0.710 -> 0.628-0.699 mice1, 0.441 -> 0.389-0.436 mice2). By construction a
  profile link holds nothing the per-session posteriors do not already hold.
- Sensitivity with injected truth: understating the accuracy is safe (true 0.51 stated 0.15:
  top-1 0.936 / 0.644), overstating is not (true 0.25 stated 0.70: 0.565 / 0.373).

Public blocks, 20 trials, no labels (`fab04_public.py`):
- Link accuracy read from the decoder agreement: 0.41 (mice1), 0.30 (mice2); with 10 trials
  0.25 and 0.13.
- 10v10 identity agreement at the frozen settings, link accuracy stated at the estimate above,
  falls from 65.4 to 58.1 (mice1) and 42.9 to 36.0 (mice2); with the inflated 3-cycle estimate
  it fell to 50.6 and 28.0. This check is biased against pooling (per-session model errors are
  shared by both halves), so it is not decisive alone.
- Cross-decoder check: pooling the shipped decoder and comparing with the per-session CNN (and
  the reverse) changes their agreement by -0.06 to -0.15 at lam 1 and -0.04 to +0.03 at lam 0.3.
  On the folds, drops of that size go with a top-1 loss; real gains go with -0.03 to +0.07.

Estimators that failed and must not be reused: the 3-cycle consistency root as a link accuracy
(reads 0.359 where truth is 0.078; chance is about 0.14); split-half link agreement as a lower
bound (it is an upper bound on accuracy squared); a two-covariance likelihood-ratio linker (worse
than plain correlation).

Verdict: no pooled Task 1 file is produced. Reopen only with a link source that is right where
the decoder is wrong.

## FAB-05 — temperature of the fused scorer

Pre-registration. The shipped temperatures (0.16 mice1, 0.12 mice2) were set for the shipped
evidence alone; the fused evidence is sharper. Expected impact +0.3 to +1.5 on Task 1. Cost: CPU
minutes (exact OCF, memoised). Success: temperature picked on one outer fold beats the shipped
temperature on the other with delta >= 0.30 and z >= 2.5.

Exact OCF, fused = shipped + 1.5 x CNN (render input), per mouse (`fab05_tau.py scan`):

| fold, regime | mouse | 0.03 | 0.05 | 0.08 | 0.12 | 0.16 | 0.22 | 0.30 |
|---|---|---|---|---|---|---|---|---|
| 4, one session (4 trials) | mice1 | 74.647 | 76.786 | 77.281 | 77.199 | 75.932 | 74.735 | 71.384 |
| 5, one session (4 trials) | mice1 | 68.213 | 74.455 | 76.932 | 76.844 | 75.377 | 74.046 | 71.343 |
| 4, four sessions pooled | mice1 | 97.586 | 98.491 | 98.266 | 97.877 | 97.636 | 96.661 | 94.682 |
| 5, four sessions pooled | mice1 | 95.489 | 97.560 | 98.004 | 97.508 | 97.606 | 97.550 | 95.548 |
| 4, one session (4 trials) | mice2 | 45.788 | 50.147 | 53.009 | 54.252 | 54.757 | 52.856 | 51.109 |
| 5, one session (4 trials) | mice2 | 45.377 | 49.681 | 52.593 | 53.791 | 54.013 | 51.726 | 49.743 |
| 4, four sessions pooled | mice2 | 75.317 | 88.228 | 90.948 | 90.001 | 86.660 | 84.514 | 76.811 |
| 5, four sessions pooled | mice2 | 81.137 | 88.440 | 92.606 | 90.701 | 89.089 | 84.881 | 77.724 |

Cross-fold read (`fab05_tau.py read`), both mice, against the shipped temperatures:

| regime | arm | picked on | temperatures | read on | shipped tau | picked tau | delta | z |
|---|---|---|---|---|---|---|---|---|
| one session | fused | fold 4 | 0.08 / 0.16 | fold 5 | 64.584 | 65.472 | +0.888 | 2.68 |
| one session | fused | fold 5 | 0.08 / 0.16 | fold 4 | 65.092 | 66.019 | +0.927 | 2.88 |
| four sessions pooled | fused | fold 4 | 0.05 / 0.08 | fold 5 | 94.154 | 95.083 | +0.929 | 1.55 |
| four sessions pooled | fused | fold 5 | 0.08 / 0.08 | fold 4 | 93.819 | 94.607 | +0.788 | 1.80 |
| one session | shipped | fold 4 | 0.08 / 0.12 | fold 5 | 61.199 | 61.249 | +0.051 | 0.20 |
| one session | shipped | fold 5 | 0.12 / 0.12 | fold 4 | 62.262 | 62.538 | +0.277 | 1.72 |

The best temperature follows decoder accuracy, so it depends on the regime. Fold 0 (three
sessions, weaker decoder, mice1 top-1 48 %) at alpha 1.5: mice1 65.328 at 0.08, 66.574 at 0.12,
66.647 at 0.16; mice2 44.049 / 47.523 / 48.241. For mice2 the single-session read prefers 0.16
and the pooled read 0.08, so 0.12 stays. For mice1, 0.12 is the choice that never loses: +1.27
(fold 4) and +1.47 (fold 5) on single sessions, -0.07 on fold 0, +0.24 / -0.10 pooled; 0.08 gains
slightly more on folds 4 and 5 and loses 1.32 on fold 0.

Decision: fused scorer uses 0.12 for both mice. Which regime the public blocks (20 trials, one
session) sit in is not known from labels.

Joint alpha x temperature read (`fab05_tau.py joint_read`), reference (1.5, 0.12 / 0.12):

| regime | picked on | alpha / tau per mouse | read on | reference | picked | delta | z |
|---|---|---|---|---|---|---|---|
| one session | fold 4 | 1.0@0.08, 1.5@0.16 | fold 5 | 65.317 | 65.707 | +0.390 | 1.51 |
| one session | fold 5 | 1.0@0.08, 1.5@0.16 | fold 4 | 65.725 | 66.241 | +0.516 | 1.81 |
| four sessions pooled | fold 4 | 1.0@0.08, 1.5@0.08 | fold 5 | 94.105 | 95.305 | +1.200 | 2.22 |
| four sessions pooled | fold 5 | 2.0@0.08, 1.5@0.08 | fold 4 | 93.939 | 94.607 | +0.668 | 1.51 |

Alpha stays 1.5: the joint scan never clears the gate on single-session reads; pooled reads favour
lower tau and sometimes lower alpha but are not the public regime.

Fused vs shipped at the decision temperatures (`fab05_tau.py decision`, alpha 1.5, fused tau
0.12/0.12):

| fold | regime | shipped | fused | delta | z | delta m1 / m2 |
|---|---|---|---|---|---|---|
| 4 | one session | 62.262 | 65.725 | +3.464 | 6.52 | +2.671 / +4.256 |
| 5 | one session | 61.199 | 65.317 | +4.118 | 7.05 | +4.416 / +3.820 |
| 4 | four pooled | 92.449 | 93.939 | +1.490 | 2.38 | +0.366 / +2.614 |
| 5 | four pooled | 92.245 | 94.105 | +1.859 | 3.20 | +0.539 / +3.179 |

## FAB-06 — the 40 orphans and open-set column cost

Pre-registration. If the 40 tail columns are wrong, forcing queries onto them should dominate the
Task 1 loss; a clean-room or table extension might recover them. Expected impact uncertain (+0 to
+5 if identifiable). Success: both mice agree on >= 20/40 replacements with controls passing.

Universe discovery (`fab06_universe.py`, 9,336 out-of-table columns + 300 locked, slack-row
Sinkhorn, public 20 trials):

| arm | mice1 / mice2 orphan40 agree | pooled agree | shuffled control | hidden-known recall (of 40) |
|---|---|---|---|---|
| shipped | 5 | 5 chars | 0 | 6 / 1 |
| CNN | 2 | 2 | 0 | 14 / 4 |
| fused | 4 | 4 | 0 | 17 / 6 |

No arm clears 20/40. The 5,000-column run (300 + 1,500 pool) gave 7/40 shipped, 4/40 fused;
hidden-known recall 24/40 mice1 but 9/40 mice2 on that bank.

Table control: among 452 table glyphs with 14+ strokes, agreement with the 40 shipped tail guesses
is 10/40 fused and 12/40 shipped vs 8/40 and 6/40 for ink-matched random pools; no 40-rank window
stands out. With `n_orphan=80`, both mice agree on ~19–20 dense 14+ look-alikes (蹦翻躏赣瓤糊翩躺)
while hidden-known found jointly is only 5–7.

Corrected tail-40 support in the 340 bank (mutual-NN column hits in mice1 blocks): identified 300
0.527, densest 40 identified 0.463, shipped tail-40 0.087 (14 of 160 column-blocks); three tail
glyphs (熬撇蔽) hit in 3–4 of 4 blocks.

Open-set fold check (`fab06_openset.py`, CNN evidence, exact OCF; 40 fold glyphs lose their column,
40 decoy 14+ columns stand in for tail; 3 draws averaged):

| fold | mouse | regime | oracle | decoy_tail | open_rows | open_slack |
|---|---|---|---|---|---|---|
| 4 | mice1 | R4 | 70.980 | 62.409 | 62.613 | 55.360 |
| 4 | mice1 | R16 | 98.563 | 87.048 | 87.154 | 80.184 |
| 4 | mice2 | R4 | 47.416 | 41.851 | 41.929 | 36.417 |
| 4 | mice2 | R16 | 86.258 | 73.157 | 73.035 | 62.093 |
| 5 | mice1 | R4 | 71.478 | 62.204 | 62.295 | 54.044 |
| 5 | mice1 | R16 | 97.779 | 86.645 | 86.763 | 77.331 |
| 5 | mice2 | R4 | 46.925 | 42.384 | 42.282 | 34.820 |
| 5 | mice2 | R16 | 85.284 | 73.922 | 73.702 | 60.669 |

Orphan-row OCF under decoy_tail is ~20 on R4 and ~23 on R16 (mice1); known-row cost ~5.6–13.1 vs
oracle on the same draw. Look-alike open-set retrieval does not beat decoy_tail.

Verdict: do not replace the tail-40 from discovery; treat them as shipped guesses until Tasks 2/3
gates clear.

## FAB-07 — Task 1 candidate file (local only)

Built `fab07_t1_candidate.py`. Scorer: live shipped logits (n=2,748 twin, w=0 parity 2,720/2,720
with the live package) + 1.5 x CNN on exact renders; bank `CleanTail340` (300 exact + shipped tail
40); decode at tau 0.12/0.12 with the shipped forest utility. `NO_SUBMIT=True`,
`submitted=False`.

Artifacts (duplicate paths for assembly bookkeeping):

- `/Volumes/pics/kaggle/SiClink/Untitled/runs/fab07_t1_candidate/task1_fused_2720.npz`
- `/Volumes/pics/kaggle/SiClink/Untitled/runs/fab04_t1_chain/task1_fused_2720.npz`

Reports: `REPORT_fab07.json` beside each file. NPZ keys: `sample_id`, `pixels` (2720x64x64 uint8
{0,255}), `choice`, fallback `pixels_shipped_tau` / `choice_shipped_tau`, `posterior`, `bank_*`,
`tau`, `scorer`.

Label-free public-block stats (not OCF):

| arm | tau | changed vs live % m1/m2 | 10v10 ID % m1/m2 | split-half OCF m1/m2 |
|---|---|---|---|---|
| shipped_live | 0.16/0.12 | 0 / 0 | 63.8 / 37.5 | 71.87 / 51.28 |
| fused_shipped_tau | 0.16/0.12 | 13.6 / 21.4 | 66.8 / 43.9 | 74.19 / 56.58 |
| fused (saved) | 0.12/0.12 | 14.1 / 21.4 | 65.1 / 43.9 | 72.64 / 56.58 |

Mice1 consistency is slightly lower at 0.12 than at shipped 0.16 on 10v10 and split-half; fold reads
still favour 0.12. Fold decision reads are in the FAB-05 decision table above.

## FAB-08 — tail-column fallback rule (exploratory, not shipped)

When a query's best column is one of the 40 unsupported tail glyphs, replace it with the best
identified column unless that tail column is supported in several blocks (column equals its own best
query's pick).

Fold emulation with truth (`fab08_tail.py fold`, CNN evidence, highest posterior; `n_real` of the 40
tail columns keep the true glyph, the rest are random 14+ decoys). Gain of `drop_all` over `tail`
when tail guesses are wrong (`n_real=0`): +3.0 (mice1 f4), +2.8 (mice1 f5), +2.4 (mice2 f4), +1.7
(mice2 f5). When all 40 tail columns are correct (`n_real=40`), `drop_all` loses 4–5 OCF.

Public label-free (`fab08_tail.py public`, fused tau 0.12/0.12): `drop_all` raises split-half
pairwise OCF vs tail from 72.64 to 76.20 (mice1) and 56.58 to 59.77 (mice2), and clears all 103/111
rows_on_tail at the cost of 7.6 % / 8.2 % decision changes. `keep_3` is a compromise (+1.37 / +1.65
split-half, 29/36 rows still on tail).

Verdict: promising only if most tail guesses are wrong; harmful if the shipped tail is right for a
query. Not applied to the FAB-07 candidate.

Fused fold read (`fab08_tail fold_fused`), shipped + 1.5× CNN render, τ 0.12/0.12, posterior
argmax on emulated 300+40 banks (exact OCF vs fold truth). Almost no query picks a tail-slot
column, so `drop_all`/`keep_k` are flat at `n_real=0`; when `n_real=40` (all tail slots correct),
`drop_all` costs 3–5 OCF (mice1 f4 77.6→72.1, mice2 54.9→51.8). Fold f5 matches f4 qualitatively.

Forest-utility decode on the same emulated banks (`fold_fused_eu`, utility indexed by glyph id
`util[q, cols[k]]`), folds 4–5: `tail_pick_frac=0` at `n_real=0` (no tail-slot picks), so
`drop_all` is still flat; tail OCF is higher than posterior-argmax (e.g. mice1 f4 82.75 vs 70.85)
because EU is the real decoder. Files: `fab/runs/fab08_tail/fold_fused_eu_f{4,5}.json`.
Public EU decode (fixed 340 bank): 214 rows pick tail columns; `drop_all` raises label-free
split-half OCF (+3.6 mice1) but is not fold-validated on tail worlds.

## FAB-09 — exact vs shipped bitmap on tail picks (CPU, public)

`fab09_exact_tail public`: for the saved candidate choices, score official OCF of the live shipped
Noto bank output vs the saved exact/CleanTail pixels (same column index). Tail rows (214/2720):
mean 93.75 OCF; identified rows: 96.66. All 214 tail rows differ pixel-wise from Noto. This is
not labeled Task 1 gain; it quantifies render mismatch on tail decisions when identities match.

## FAB-10 — decode levers screened (CPU, folds 4–5)

`fab10_decode_levers all` — exact OCF, fused + render CNN, R4 single-session decode.

| lever | cross-read Δ | z | verdict |
|---|---|---|---|
| τ (0.16, 0.12) mice1 asym | −0.63 to −0.73 | ~−3.5 | reject (keep 0.12/0.12) |
| τ (0.08, 0.12) | +0.04 | ~0.2 | no gate |
| α 1.25 | +0.03 to +0.24 | 0.17–1.52 | no gate |
| α 1.75 | −0.56 to −0.68 | ~−3.2 | reject |
| logit mean over 4 sessions | +28 | ~28 | fold-oracle (4× same glyph); not public regime |

Report: `fab/runs/fab10_levers/REPORT.json`. Default `task1_fused_2720.npz` unchanged.

## FAB-11 — session logit pool on public (CPU) — rejected

Mean fused logits over four sessions per mouse, then EU decode. Fold-labeled gain matches FAB-10
logit_pool (+28 OCF), but public label-free 10v10 falls to ~26% and split-half to ~39 OCF (94%
rows change). NPZ not kept in `fab04_t1_chain`; see `runs/fab11_logit_pool/REPORT.json`.

## FAB-13 — margin-gated fusion and R10 consensus (CPU) — rejected

`fab13_decode_variants`: gate CNN term by shipped posterior margin; R10a=R10b else R20.
Margin gate loses on folds (−0.78 to −1.50 OCF, z ~−2 to −3.5); public 15% rows change, split-half
worse. Consensus moves 0.26% of rows (halves rarely agree on R20). Report: `fab/runs/fab13_variants/`.

## FAB-14 — asymmetric τ (CPU) — no gate

`(0.12, 0.16)` mice2: best read f5→f4 +0.25 OCF (z 1.43); `(0.08, 0.12)` mice1: +0.04 (z 0.2).
Keep uniform τ=0.12/0.12 for the default candidate.

## FAB-12 — shipped EU guard (CPU) — rejected

Per query, take fused EU argmax only when `EU_fused >= EU_shipped` (`fab12_ship_guard`).
At margin 0, fold means drop 0.93–1.18 OCF (z ~−2.4 to −3.0). Do not use.

## FAB-15 — fused vs shipped miss analysis (CPU)

Outer folds 4+5, R4 per-session decode (τ 0.12/0.12, forest EU): 5,440 query-rows; **1,659**
ship→fuse pick changes (30.5%). Mean Δ **+3.60** OCF (fused wins 985 / hurts 674); when picks differ,
avg gain **+43.4** vs hurt **−34.3**. mice2 changes **38.5%** of rows (+4.04 mean Δ) vs mice1 **22.5%**
(+3.15). Hints: hurts are large but rarer; mice2 drives most churn. When fusion changes the pick and loses,
674 rows at **−34.3** OCF mean (mice1 **−43.8**, mice2 **−29.1**); hurts spread evenly across sessions 0–3.
Artifacts: `fab/runs/fab15_miss/`.

## FAB-16 — honest decode variants (CPU) — rejected

Fold-honest R4 screen vs FAB-07 baseline (fused logits + τ 0.12/0.12 + EU argmax):

| variant | f4→f5 Δ | z | f5→f4 Δ | z |
|---|---|---|---|---|
| posterior argmax (no EU) | +0.02 | 0.10 | −0.16 | −0.72 |
| EU mix 85% fused / 15% shipped | −0.0003 | −0.002 | +0.22 | 1.04 |
| per-row logit spread | −1.31 | −4.54 | −0.79 | −2.89 |

No variant clears Δ≥0.30 & z≥2.5. Report: `fab/runs/fab16_decode/REPORT.json`. Default unchanged.

## FAB-17 — decode grid (CPU) — rejected

Follow-up from FAB-16: mice1 shipped-only / mice2 fused **−2.10** (f4→f5, z −5.36); EU mix w=0.95 best read
f5→f4 **+0.27** (z 2.55) but **Δ<0.30**; w=0.70 negative on f4→f5. Report: `fab/runs/fab17_decode/`.

## FAB-18 — mice2-only EU mix (CPU) — rejected

Blend shipped/fused EU on mice2 only (mice1 full fused): w∈{0.90,0.95,0.98}; best f5→f4 m2_mix_95
**+0.19** (z 2.23). No gate. Report: `fab/runs/fab18_mice2_mix/`.

## FAB-19 — uniform τ sweep (CPU) — rejected

τ∈{0.10,0.11,0.13,0.14} both mice on fused R4 decode; best f4→f5 τ=0.11 **+0.13** (z 0.83). Keep 0.12/0.12.
Report: `fab/runs/fab19_tau/REPORT.json`.

## FAB-20 — disagreement / mice2 margin gates (CPU) — rejected

FAB-15-motivated deployable gates on outer folds (R4):

| variant | worst Δ | z (f4→f5) |
|---|---|---|
| fuse only when ship≠fuse EU pick | −2.37 | −6.10 |
| mice1 disagree-only / mice2 full fuse | −1.62 | −5.75 |
| mice2 disagree-only | −2.85 | −5.99 |
| mice2 margin-gated α (mice1 full fuse) | −0.46 | −1.56 |

All hurt vs fused baseline; no gate. Report: `fab/runs/fab20_margin_gate/REPORT.json`.

## FAB-21 — EU mix w=0.95 public (CPU) — label-free only

No NPZ write. **1.21%** R20 rows change vs FAB-07 fused decode; split-half OCF **+0.19** mice1 /
**−0.22** mice2 vs fused baseline (10v10 ~unchanged). Does not clear fold gates; not a default lever.
`fab/runs/fab21_eumix_public/public.json`.

## FAB-22 — T3 shipped + α×CNN logits (CPU, fold 0) — rejected

Frozen `revised_f0_*` ship posteriors + `exp228b` `LL_t3_Cal_*` (CPU repair, fold 0). T1-style
`log(ship)+α·rowz(CNN)` then τ=2.0 sinkhorn **drops** mean OCF **~−6** (mice1) / **~−3** (mice2) vs
exp69 shipped at every α∈{0.5…2.0}. No f4/f5 T3 logit cache on disk. Report: `fab/runs/fab22_t3_fusion/`.

## EXP231 fold 1 (read-only) — `KILL_OUTER`

`runs/exp231_t2_cnn_fusion/f1/REPORT.json` (inspect only; job untouched):

- **w_star** = **0.25** (inner gain **+0.552** util vs w=0)
- **FUSED vs EXP192:** pooled **Δ = −0.043**, **z = −0.214** (gates Δ≥0.30, z≥2.5)
- **Verdict:** `KILL_OUTER`

## EXP231 fold 0 (read-only) — `KILL_OUTER`

Inspect-only `runs/exp231_t2_cnn_fusion/f0/REPORT.json` (did not touch `exp231-wt` or the running job):

- **w_star** = **0.25** (inner LODO utility pick; inner gain **+0.123** vs w=0)
- **FUSED vs EXP192 (outer session 4):** pooled **Δ = −0.123**, **z = −0.589** (n=4816, gates Δ≥0.30, z≥2.5)
- Per-mouse outer OCF: EXP192 48.93 / 34.35 → FUSED 48.82 / 34.21 (mice1 / mice2)
- **Verdict:** `KILL_OUTER` — fusion at selected w does not beat EXP192 on held-out day

## FAB-24 — CNN evidence temperature (CPU) — rejected / closed

At fixed α=1.5, τ=0.12/0.12: multiply CNN **before** row-z is **invariant** (all Δ=0). Post row-z
temperature `α·t·rowz(CNN)` (effective α=1.5·t): best f5→f4 **t=0.75** **+0.23** (z 1.09); **t≥1.25** hurts
(z −2.7..−5.4). No gate. Family closed with manifest. `fab/runs/fab24_cnn_temp/`.

T1 decode **stopped** — full reject list: `fab/T1_DECODE_LEVER_MANIFEST.json` (mirror under `runs/fab04_t1_chain/`).

## FAB-27 — top-k exact-OCF MBR (CPU) — rejected (fold-oracle)

Fused posterior **top-4**, crisp uint8 bank glyphs only (no gray). Nested reads look huge
(**f4→f5 Δ=+18.90, z≈30.5**; **f5→f4 Δ=+16.82, z≈29.3**) because decode picks
`argmax_c OCF(render_c, GT_query)` among top-k — **uses fold truth at decode**, not a public
regime. **Not deployable** (`deployable_pass=false`). Do not ship. `fab/runs/fab27_topk_mbr/`.

## FAB-26 — convex pixel mix (aborted)

Gray ink mix λ∈(0,1) when shipped-τ vs fused picks differ; **aborted** (no `REPORT.json`).
Aligned with EXP230 gray expected-OCF kill (T3 **22.7→2.1**). Do not spend CPU on mid-λ blends.

## EXP231 fold 2 (read-only) — `KILL_OUTER`

`runs/exp231_t2_cnn_fusion/f2/REPORT.json`: **w_star=0.5**, FUSED vs EXP192 pooled **Δ=+0.192**, **z=0.664**
(gate Δ≥0.30, z≥2.5). **Verdict:** `KILL_OUTER`.

## FAB-25 — EXP231 T2 w-grid on cached f0 (CPU)

Re-scored outer session from `exp192_*_d3.npz` + `cnn_*_outer.npy` with `add_evidence`; matches
`outer_per_sample.npz` at w=0 and w*=0.25. Pooled OCF monotone **↓** as w↑ (best w=0; w=0.25 **−0.123**).
`fab/runs/fab25_exp231_f0_w/REPORT.json`.

## FAB-23 — disagree-only EU guard (CPU) — rejected

On rows where shipped vs fused EU argmax differ, revert to shipped when `EU_ship > EU_fuse`
(FAB-12 style, but only on disagreements). Still loses **−0.76..−1.18** OCF (z ~−2.4..−2.95).
Report: `fab/runs/fab23_disagree_guard/`.

## Disclosures

- The EXP228 standalone script (`scripts/exp228_whitened_v1_cnn.py`) used
  `.cache_tmp/hybrid_exact_ocf_2748.npz` as its MBR utility, which the repo bans for gates and
  packaging, and its Task 1 scoreboard averaged four blocks including session 4. Its scores were
  real official OCF of the decisions made, but no FAB result depends on them: FAB-01 uses the exp40
  forest utility and FAB-02 the shipped loaders and forests. Nothing here reads `hybrid_S`.
- FAB-01 scores every arm with an ideal gallery (binarized true glyph of the chosen identity);
  FAB-02 scores the rendered glyph, as shipped.
- The CNN encoders for confirmation folds were trained with the committed EXP228 code and
  hyperparameters. For folds 4 and 5 the only change is a per-session readout for four sessions
  instead of three (`Encoder4` in `fab/fab02_t1_shipped_fusion.py`).
- All artifacts are under `fab/runs/` (git-ignored). No cloud GPU, no Kaggle submission,
  `ALLOW_KAGGLE_SUBMIT=False` asserted in every script.
