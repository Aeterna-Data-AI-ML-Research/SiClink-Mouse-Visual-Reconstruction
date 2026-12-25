# EXP251: the presentation order is shared across sessions and mice (2026-12-22)

**Status: shared order confirmed. Exact order NOT recovered. No decoding gain.** No submission, packaging, refit or cloud compute.
EXP202 was wrong that the early window carries nothing. Its conclusion that the order is hard to recover still stands.

## Where things stand

| | Public LB |
|---|---:|
| `shipeixing/siclink-v10-lb63-03739-open-solution` rebuild (submitted 2026-12-22) | 63.03 |
| Best team-built package (EXP243) | 54.98614 |
| Leaderboard ranks 1 / 2 / 3 / 4 / 20 on 2026-12-22 | 92.16 / 77.15 / 74.65 / 70.49 / 64.35 |

92.16 needs a three-task sum of 276.5, so Task 3 is at least 76.5 even with 100 on Tasks 1 and 2.
v10 reports 25.6 for Task 3 in its own validation.

## Why EXP202 missed it

Characters are shown back to back, so the first ~40 ms of a trial still carry the previous character's response.
EXP202 compared repeats *within* a session, where each repeat follows a different character, and correctly saw zero.
The sequence is the same in every session, so the comparison has to be made *across* sessions.

## Evidence (training data unless stated)

| Check | Result | Control |
|---|---|---|
| 0-40 ms, 2v2 repeats within a session | -0.002 to +0.001 | |
| 0-40 ms, 4v4 repeats across sessions | +0.004 to +0.009 | shuffled -0.002 to +0.001 |
| 240-250 ms, 4v4 across sessions | +0.019 | a quarter of this (4 different predecessors) is 0.0048 |
| 0-40 ms, mouse 1 predicts mouse 2, held-out glyphs | r 0.055, z 17 | null -0.001 +- 0.003 |
| Link matrices, mouse 1 vs mouse 2 | r 0.0546 | reversed direction 0.0022 |
| Links from sessions 1-3 (p > .95), scored on raw session 4 (first link score) | +1.25 | reversed -0.03 |
| **Session 5 (Task 2 test), mouse 1**, recovered links p > .9 | +0.202 +- 0.040 | reversed +0.043, random -0.024 |
| **Session 5 (Task 2 test), mouse 2**, recovered links p > .9 | +0.068 +- 0.020 | reversed -0.034, random +0.020 |

Session 5 used EXP192 predictions as noisy labels. A direct mouse 1 vs mouse 2 comparison on day 5 showed no agreement
(r -0.0018 +- 0.0015), but only about 7% of its pairs would be correctly labelled in both mice, so it has no power.

## Method

1. Continuity score: log likelihood ratio that trial j starts where trial i ended, calibrated inside trials
   (about 1.5 nats per link for mouse 1, 1.0 for mouse 2, per recording).
2. EM over 2 mice x 4 sessions for `pi[g, h]` = P(h directly follows g), with each trial having one successor and one
   predecessor. About 5,880 links should join two training trials.
3. Decoding: a group's glyph posterior gets log evidence from its likely neighbours in the same session.

## The EM confidence cannot be trusted

Same EM, three link scores, links from sessions 1-3, judged on the raw 0-40 ms evidence of unseen session 4:

| Link score | Script | Links at p > .95 | Held-out evidence | Reversed |
|---|---|---:|---:|---:|
| Carry-over into 0-40 ms, raw counts | `em.py` | 334 | **+1.25** | -0.03 |
| Residual brain state over 0-125 ms | `em2.py` | 302 | +0.02 | +0.08 |
| Both | `em3.py` | 638 | +0.38 | +0.07 |

The residual-state version reports hundreds of near-certain links with no held-out support, so the EM can convince itself of noise.
Its "expected correct" counts are not estimates of recovery. How many of the first version's links are exact neighbours, and not
characters that merely look like the true neighbour, is unknown. The state continuity measured inside trials gave no usable link
between trials.

## Leak-free decoding test (session 4 as the unseen day, links from sessions 1-3 only)

Top-1 accuracy over 2,748 glyphs, one simple template decoder (far weaker than v10), order weight fixed at 1.

| Arm | Mouse 1 | Mouse 2 |
|---|---:|---:|
| Baseline | 9.17% | 5.35% |
| + links, first score | 9.32% | 5.46% |
| + links, first score, reversed / scrambled | 7.71% / 8.01% | 4.91% / 5.06% |
| + links, combined score | 9.13% | 5.39% |
| Diagnostic: half of the neighbours' true identities given | 11.5% | 5.7% |

+0.15 and +0.11 points are about 4 and 3 glyphs, which is noise. **KILL in this form.** Reopen only with a link score that raises
held-out evidence, or with a much stronger decoder supplying the neighbours.

## Reproduce

Scripts are in `scripts/exp251_presentation_order/`. Copy them to one scratch folder and run them there; intermediates are
written next to the scripts. Keep to 2-3 workers, since each needs a few hundred MB.

## Rules status

The rules ban hand labelling and human prediction of test records. They do not mention presentation order or unlabelled
test recordings. Participants have asked the host directly (threads 766622 and 770969). The host replied that exploring the
recordings is welcome if a solution complies with the rules and is reproducible, and has not given a yes or no.
Using another team's released predictions as-is does not meet the host's reproducibility standard for prizes (thread 767644).
