# SiClink research review · EXP206–215

**15 December 2026 · Decision — retain EXP192 at its recorded public score of 48.14393.** No submission, packaging, full refit, cloud compute or change to the locked package. All ten experiments ran locally. The strongest evidence is for improving Task 1 candidate coverage and rendering. The new Task 3 blend is a research candidate. Task 2 should stay unchanged.

## Decision table

Numbers are exact task-level PNG OCF changes on the two validation folds. The comparison column matters because the runs answer different questions.

| Experiment | Comparison | First fold Δ | Second fold Δ | Decision |
|---|---|---:|---:|---|
| 206 · restored gallery | Task 1 simulated 40 missing characters, f4 / f5 | +7.231 | +8.088 | Prioritize a matched public-model rebuild |
| 207 · exact output font | Task 1 frozen decisions, f4 / f5 | +0.650 | +0.521 | Retain the renderer |
| 208 · five-bin CNN | Task 3 vs exp70, f0 / f1 | −2.336 | −2.719 | Reject standalone |
| 209 · calibrated CNN | Task 3 vs exp70 | −1.038 | −1.211 | Keep calibration within the CNN branch |
| 210 · image and timing shifts | Task 2 vs EXP192 | −10.063 | −8.055 | Reject replacement |
| 211 · held-day readout | Task 2 vs EXP192 | −10.914 | −8.365 | Reject replacement |
| 212 · empirical Bayes plus exp70 | Task 3 vs exp70 | +0.086 | −0.025 | Inconsistent |
| 213 · Task 1 pseudo-labels | Task 3 vs matched replay | −0.026 | −0.086 | Reject this teacher |
| 214 · grayscale, entropy ranks 1–8 | Task 3 vs exp70 | +0.006 | +0.008 | Investigate wider coverage |
| 215 · multiscale plus exp70 | Task 3 vs exp70 | +0.155 | +0.070 | Positive in all four cells, insufficient evidence |
| 214 + 215 · exploratory | Task 3 vs exp70 | **+0.161** | **+0.077** | Below the promotion threshold |

### What could move the score

1. **Task 1 is the first priority.** Recover the original EXP85 refit or reproduce its 2,720 original-bank decisions before changing the gallery. Then verify the uncertain rare characters with independent cross-mouse assignments and a planted known-glyph control. Preserve the exact renderer. The controlled missing-character experiment is too different from the public task to support a leaderboard prediction.
2. **Task 3 has two distinct opportunities.** EXP215's blended posterior increased top-100 recall from 53.88% to 56.32% and from 53.28% to 55.00%. It recovered 759 / 676 missed glyphs and displaced 407 / 427 previous hits. The decoder still converts relatively few of these gains into OCF. Test a frozen probability calibration learned on inner repeats. Separately, evaluate grayscale gain across prespecified entropy bands on fresh rows, including a random low-entropy control. Average time per optimized image on the single-CPU demo was about 70 seconds, so accelerate that path before wider application.
3. **Preserve EXP192 on Task 2.** The new CNN proxy is far behind the existing solution. Image-shift selection cost OCF in both folds. Timing averaging and readout adaptation helped their immediate baselines but could not close the gap. Any future test should introduce one change at a time into the stronger native decoder.

### Task 3 combined policy

Use the EXP214 action when its exp70-based posterior check accepts an optimized image in the top eight entropy ranks per session, otherwise use EXP215's multiscale blend. Both decisions are independent of outer ground truth. This exploratory combination followed evaluation of its components. It should be confirmed on fresh held-out repeats.

| Fold | exp70 | Combined | Δ | Paired 95% interval for Δ | z |
|---|---:|---:|---:|---:|---:|
| f0 | 22.51963 | 22.68022 | +0.16059 | [−0.038, +0.350] | 1.62 |
| f1 | 22.63089 | 22.70776 | +0.07686 | [−0.129, +0.281] | 0.74 |

The mean Task 3 delta is +0.119. At equal task weights this corresponds to +0.040 overall **if** the effect transferred unchanged. Both intervals include zero. The previous EXP198 package gained +0.128 Task 2 OCF locally and lost 0.07309 on the leaderboard. A forecast of 58+ is unsupported.

### Grayscale follow-up

Of 96 selected rows, 69 improved against exp70. That is only 0.33% of evaluated rows optimized. The follow-up ranks 5–8 were added after observing ranks 1–4, so the pooled z values are exploratory. The absolute effect of this narrow policy is small.

| Fold | Entropy ranks | Accepted / tried | Wins | Expected Δ on accepted | Actual Δ on accepted | Full OCF | Full Δ | z |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1–4 | 24/24 | 17 | +1.491 | +1.718 | 22.52249 | +0.00285 | 1.77 |
| 0 | 5–8 | 24/24 | 16 | +1.657 | +2.024 | 22.52300 | +0.00336 | 2.18 |
| 0 | 1–8 | 48/48 | 33 | +1.574 | +1.871 | 22.52585 | +0.00622 | 2.85 |
| 1 | 1–4 | 24/24 | 18 | +1.685 | +2.503 | 22.63505 | +0.00416 | 2.35 |
| 1 | 5–8 | 24/24 | 18 | +1.723 | +2.376 | 22.63484 | +0.00395 | 2.02 |
| 1 | 1–8 | 48/48 | 36 | +1.704 | +2.439 | 22.63900 | +0.00810 | 3.06 |

## Equal-weight local diagnostic

This combines fold means from different validation protocols. It uses the renderer-only Task 1 comparison on the complete labeled galleries, identical EXP192 Task 2 and the respective Task 3 policy. The artificial 40-character damage is excluded. The scale differs from the public test and the result is not a leaderboard estimate.

| Stack | Task 1 | Task 2 | Task 3 | Equal mean |
|---|---:|---:|---:|---:|
| Matched controls | 61.797 | 38.055 | 22.575 | 40.809 |
| Source Han and combined Task 3 | 62.383 | 38.055 | 22.694 | 41.044 |
| Change | 0.585 | 0.000 | 0.119 | 0.235 |

## Task 1 — Candidate coverage and rendering

The disclosed list and the original gallery agree on 300 of 340 characters. The analysis replaces the 40 unmatched entries with the publicly described two-component glyphs, including 杕. No test row labels or other team's predictions were imported. The rare-character list is an external hypothesis. Independent labeled confirmation of those 40 public identities is unavailable.

| Exact OCF comparison | f4 control → candidate | f5 control → candidate | Δ f4 / f5 | Glyph z f4 / f5 |
|---|---:|---:|---:|---:|
| EXP206 · L79, 40 distractors → restored list | 52.783 → 60.014 | 51.337 → 59.425 | +7.231 / +8.088 | 8.26 / 9.43 |
| EXP207 · fixed L79 + L84 picks, Noto → Source Han | 62.308 → 62.957 | 61.287 → 61.808 | +0.650 / +0.521 | 12.14 / 12.27 |
| Combined · L79, damaged Noto → restored Source Han | 52.783 → 60.628 | 51.337 → 59.926 | +7.845 / +8.589 | 8.90 / 9.99 |

**What the test establishes.** Each four-repeat fold includes 340 unseen glyphs, four independently shuffled sessions and two mice, totaling 2,720 decisions per fold. EXP206 randomly replaced 40 correct candidates with the same 40 distractors using seeds 20604 and 20605. Restoring them improved the affected rows by 38.36 / 39.90 and the other rows by 3.08 / 3.85. A missing glyph can disrupt other assignments because each session shares a candidate bank. This simulation measures sensitivity to missing candidates. The public test has 20 repeats and its 40 rare glyphs differ from randomly withheld training glyphs.

**Rendering.** EXP207 held decisions fixed at τ 0.16 for mice1 and 0.12 for mice2, using per-block double-centered EXP85 scaling. Source Han matched all 2,748 training images after canonicalizing 㬵 to 胶 and 塞 to 塞. Every correct binary prediction has OCF 100. The two folds had 1,454 and 1,412 exact IDs. The combined test uses L79 throughout to measure the actual joint effect in one model. Adding the two headline deltas would mix decoders.

### Public Task 1 diagnostic · TRANSDUCTIVE

| Gallery | 10v10 ID mice1 / mice2 | 10v10 pair OCF mice1 / mice2 | R20 unique mice1 / mice2 | Picks in changed slots |
|---|---:|---:|---:|---:|
| Original | 63.46% / 37.06% | 71.47 / 50.91 | 337 / 333 | 220 |
| Corrected | 82.28% / 50.44% | 87.52 / 62.75 | 340 / 339 | 315 |

The public comparison uses the same recovered five-model EXP84 v4 bag and L79 in both arms. The original EXP85 full-refit checkpoint path was unavailable. With the original gallery this implementation matches 2,559 of 2,720 EXP192 choices (94.08%). Switching galleries changes 779 identities within the matched model, 331 for mice1 and 448 for mice2. The corrected version differs from EXP192 on 778 rows. These are split-half consistency and disagreement statistics. They do not measure public accuracy.

## Experiment design and review

Each Task 2 fold has 2,408 glyphs per mouse and four repeats on one unseen day (session 4 on f0, session 3 on f1). Each Task 3 fold holds out repeat 4 across three training days, for 7,224 trials per mouse. All 28,896 Task 3 decisions and all 9,632 Task 2 decisions across the two folds count in their respective policy evaluations. The two folds overlap, so these totals count evaluations rather than unique examples. The original exp70 posterior reproduces every stored top-100 hit and output choice. Task 2 control scores match the EXP192 per-row archive within 0.0001.

Binary decisions use the existing utility matrices to select the glyph of highest predicted expected OCF under the Sinkhorn posterior. Final scoring uses the official PNG-parity OCF path via siclink.metrics.eval_ocf_uint8, with cached exact scores for repeated binary image pairs. The utility used to choose an action is an approximation. The held-out scores use the official evaluator. Paired bootstrap z uses 2,000 resamples grouped by glyph across both mice and sessions within each fold. Estimates do not account for selection across all historical experiments. For a replacement we require at least +0.30 OCF and z ≥ 2.5 on each matched fold, plus the repository's refit gate. No refit or packaging was performed.

- **EXP208** trained one CNN per mouse, fold and binning. Inputs were 64×64 gray images. The core used 9/7/5/5 convolutions, two average pools, two residual blocks and a rank-three temporal readout with learned spatial masks, session gain, bias and deltas. Trial features were square-root counts with a 3/8 offset, from 40 to 250 ms. Five bins span 42 ms each. AdamW used batch 64, one-cycle learning rates 0.003 and 0.0005, random ±1 pixel shifts and nine-shift test averaging. Noise-whitened MSE used 40% sample covariance and 60% diagonal. Each proxy fit on 2,068 glyphs and repeats 1–2 for 90 epochs. The final model continued for 30 epochs on all 2,408 training glyphs and repeats 1–3. This is a one-seed warm start per cell, a smaller experiment than the disclosed ensemble. Seeds were 20615 + 10 × fold + mouse number, then +100 for fine-tuning. The initial decoder used diagonal noise and temperature 2.
- **EXP209** estimated a 70/30 regularized noise basis and per-direction offsets, slopes and model-error variance. The 340 inner held glyphs on repeat 3 were split 170/170 to fit and choose parameters, then calibration coefficients were refit on all 340. All four five-bin cells selected T 1.5 and κ 0. Calibration as a whole helped, but this does not establish a benefit from extra model-error variance.
- **EXP210 · TRANSDUCTIVE** searched 169 integer image shifts in [−6,6]² by matching predicted covariance to held-day cross-half covariance. The selected (dx,dy) were (0,0) and (1,1) on f0, (0,−1) and (−1,1) on f1 in mouse order. Query rows were shuffled for decoding. An additional arm averaged standardized spike views at −20, −10, 0, +10 and +20 ms. This is a standalone encoder test. It does not measure the benefit of adding a shift to EXP192 itself.
- **EXP211 · TRANSDUCTIVE** trained a new held-day readout against soft Sinkhorn assignments from the same target block, freezing the core. Mice1 used inverse-square day-gap initialization, 10 rounds of 80 epochs and L2 weight 10. Mice2 used equal-day initialization, one 80-epoch round and L2 weight 30. The matched comparator is EXP210 spatial without timing averaging. No target labels guided the updates.
- **EXP212** learned nonnegative weights per direction on the CNN, same-session and other-session means using inner repeats. Mean CNN weight ranged from 94.4% to 95.0%. A fixed half-and-half posterior blend with exp70 added 765 / 694 top-100 hits while losing 456 / 483 existing hits. More correct glyphs appeared in the lists, yet the final OCF decisions did not improve consistently.
- **EXP213 · TRANSDUCTIVE** used the public Task 1 bank, a separate auxiliary readout, confidence-weighted loss with multiplier 2, opposite ten-repeat halves for assignment and response, and ten fine-tuning epochs with source replay. The teacher was trained solely on that fold's permitted training repeats. Half agreement was 35.5% / 16.6% on f0 and 34.5% / 17.0% on f1. The matched replay-only arm used the same source batches. Both folds favored replay alone.
- **EXP214** optimized pixels from the exp70 binary action using the official tensor operations for overlap and a detached alignment, with finite subgradients at masked divisions. Each row used two runs of 30 Adam steps, learning rate 0.25, 16 posterior draws per step and 128 independent draws for acceptance after 8-bit rounding. Demo parity error was 0.00000463 OCF. Row seeds were 21415 + 50000 × fold + 10000 × zero-based mouse + row. The primary policy selected four highest-entropy rows per session block. A follow-up held the rule fixed on ranks 5–8. Rows outside the gate retain exp70. This is a targeted pilot, with no evidence yet on most lower-entropy rows.
- **EXP215** repeated the CNN fit with ten 21 ms bins. The multiscale arm averaged temperature-scaled five- and ten-bin log likelihoods before Sinkhorn. The latency arm estimated the peak reproducible time bin for each unit on repeats 1–3 and tapered residual weights around that peak. A final fixed 50/50 posterior blend combined the multiscale decoder with exp70. The repeated use of these folds makes this an exploratory follow-up.

## Provenance and reproducibility

The design uses the user-supplied Bowen1314 discussion and independent repository code. The reported 59.31402 belongs to that author's system. This study did not reproduce the author's full ensemble, exact training procedure, full utility table or broad pixel optimization. The external assets are [Source Han Sans SC Regular 2.005](https://github.com/adobe-fonts/source-han-sans/tree/2.005R) under SIL OFL 1.1 and the [general standard character list](https://github.com/jaywcjlove/table-of-general-standard-chinese-characters) under MIT. File hashes and the mapping audit are in [task1_audit.json](../runs/bowen_calibrated/task1_audit.json).

All runs used local CPU and Apple Metal. Resume artifacts are under `.cache_tmp/exp206_215/`, including training states every four epochs, shift grids every 13 offsets, readout rounds, exact pair scores, cell predictions and individual grayscale actions. Logs and JSONs are in [runs/exp206_215](../runs/exp206_215/). Entry points are the `scripts.exp206_candidates`, `exp206_cv` (206, 207, 206207), `exp208_encoder` (5, 10), `exp209_decode` (208, 209, 212, 215), `exp210_spatial` (210, 211), `exp213_augmentation`, `exp214_pixels` (default and --expand) and `exp206_215_review` modules under scripts. Each is resumable with the same arguments and existing caches. The final verification checks the EXP192 package against its pinned SHA-256.

## Full-fold results

OCF is the mean of the two mouse scores. Each Δ and z compares against the locked task control. The last column isolates the change from the earlier experimental variant. The two folds share data, so their z values are separate.

| Run | Fold | Mice1 | Mice2 | OCF | Control | Δ | z | Top 100 | Prior | Δ from prior |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 208 | 0 | 20.936 | 19.432 | 20.184 | 22.520 | -2.336 | -15.05 | 44.37% | exp70 | -2.336 |
| 208 | 1 | 21.285 | 18.539 | 19.912 | 22.631 | -2.719 | -17.30 | 42.91% | exp70 | -2.719 |
| 209 | 0 | 22.791 | 20.171 | 21.481 | 22.520 | -1.038 | -7.38 | 53.18% | 208 | +1.297 |
| 209 | 1 | 23.259 | 19.582 | 21.420 | 22.631 | -1.211 | -8.31 | 51.87% | 208 | +1.509 |
| 210zero | 0 | 35.086 | 25.661 | 30.373 | 41.639 | -11.265 | -21.24 | — | EXP192 | -11.265 |
| 210zero | 1 | 23.300 | 27.817 | 25.559 | 34.472 | -8.913 | -18.67 | — | EXP192 | -8.913 |
| 210spatial | 0 | 35.086 | 25.316 | 30.201 | 41.639 | -11.438 | -21.31 | — | 210zero | -0.173 |
| 210spatial | 1 | 23.971 | 26.220 | 25.095 | 34.472 | -9.376 | -19.47 | — | 210zero | -0.463 |
| 210spatiotemporal | 0 | 36.736 | 26.416 | 31.576 | 41.639 | -10.063 | -19.36 | — | 210spatial | +1.375 |
| 210spatiotemporal | 1 | 25.845 | 26.989 | 26.417 | 34.472 | -8.055 | -16.69 | — | 210spatial | +1.322 |
| 211adapted | 0 | 36.144 | 25.305 | 30.725 | 41.639 | -10.914 | -20.63 | — | 210spatial | +0.524 |
| 211adapted | 1 | 25.716 | 26.499 | 26.107 | 34.472 | -8.365 | -17.25 | — | 210spatial | +1.012 |
| 212 | 0 | 22.843 | 20.010 | 21.427 | 22.520 | -1.093 | -7.90 | 50.18% | 209 | -0.055 |
| 212 | 1 | 23.187 | 19.687 | 21.437 | 22.631 | -1.194 | -8.00 | 48.32% | 209 | +0.017 |
| 212blend | 0 | 24.357 | 20.853 | 22.605 | 22.520 | +0.086 | 0.84 | 56.02% | 212 | +1.178 |
| 212blend | 1 | 24.880 | 20.332 | 22.606 | 22.631 | -0.025 | -0.23 | 54.74% | 212 | +1.169 |
| 213replay | 0 | 22.815 | 20.088 | 21.452 | 22.520 | -1.068 | -7.68 | 50.11% | 212 | +0.025 |
| 213replay | 1 | 23.239 | 19.647 | 21.443 | 22.631 | -1.188 | -7.93 | 48.19% | 212 | +0.006 |
| 213 | 0 | 22.773 | 20.078 | 21.426 | 22.520 | -1.094 | -7.88 | 49.97% | 213replay | -0.026 |
| 213 | 1 | 23.080 | 19.634 | 21.357 | 22.631 | -1.274 | -8.52 | 47.96% | 213replay | -0.086 |
| 215 | 0 | 22.058 | 20.105 | 21.081 | 22.520 | -1.438 | -9.91 | 47.27% | 212 | -0.345 |
| 215 | 1 | 22.291 | 19.378 | 20.834 | 22.631 | -1.797 | -11.90 | 45.30% | 212 | -0.603 |
| 215multiscale | 0 | 22.860 | 20.272 | 21.566 | 22.520 | -0.953 | -6.99 | 51.95% | 212 | +0.140 |
| 215multiscale | 1 | 23.156 | 19.771 | 21.464 | 22.631 | -1.167 | -8.08 | 50.02% | 212 | +0.026 |
| 215latency | 0 | 22.067 | 20.017 | 21.042 | 22.520 | -1.478 | -10.38 | 47.39% | 215 | -0.040 |
| 215latency | 1 | 22.406 | 19.381 | 20.893 | 22.631 | -1.738 | -11.46 | 45.33% | 215 | +0.059 |
| 215multiblend | 0 | 24.422 | 20.928 | 22.675 | 22.520 | +0.155 | 1.56 | 56.32% | 212blend | +0.070 |
| 215multiblend | 1 | 25.044 | 20.359 | 22.701 | 22.631 | +0.070 | 0.68 | 55.00% | 212blend | +0.095 |

**Verified EXP192 SHA-256**  
3ff0dd10fa446aea86c8013c5f34e0181dc2342cea14d8cc20a8a6144e824083

[Full comparison JSON](../runs/exp206_215/comparisons.json) · [Grayscale results](../runs/exp206_215/exp214combined.json) · [Combined policy](../runs/exp206_215/exp215stack.json) · [Public Task 1 diagnostic](../runs/exp206_215/public206.json)
