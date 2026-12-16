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
