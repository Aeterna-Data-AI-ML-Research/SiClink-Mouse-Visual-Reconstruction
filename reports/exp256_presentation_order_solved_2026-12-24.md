# EXP256: the presentation order, solved (2026-12-23/24)

**Result in one line:** the fixed order in which the characters were shown can be recovered from the spikes alone, and it names test trials far better
than their own 250 ms do. Task 3 on held-out trials rises from 25.4 to 72.6 OCF, and Task 2 is solved for both mice (in rehearsals 100% named right for mouse 1 and 95% for mouse 2).

Code: `scripts/exp256_order_v2/`. Outputs: `runs/exp256_order_v2/` (not committed).

## Is it allowed?

Host statement, forum thread 770969: "Presentation order: Yes, inferring or reconstructing the stimulus presentation order solely from the released neural
recordings is permitted. We will not provide or confirm any additional experimental details." The method must be automated and fully reproducible.
We use spike times, unit numbers and the training labels. We do not use file order, sample ids or timestamps.
The hosts have also said that reusing predictions one cannot reproduce does not meet the prize standard (thread 767644). Task 1 was therefore rebuilt from our own models in EXP257
(`reports/exp257_task1_clean_2026-12-24.md`), and no v10 prediction is used in this package.

Checked against the rules page on December 24: one submission per day from one account (B.2), private notebook and data, no sharing (B.4, C.5d), no hand labelling (C.4b), borrowed code under
an open-source licence and credited (B.5d, foundational rule 6c), code and weights kept so that the submission can be reproduced on request (B.7).

## What the data turned out to be

- A recording is five passes. Each pass shows all 2,748 training characters once, in its own order.
- The five orders are the same in all eight labelled recordings, for both mice, and in the Task 2 session.
- Four repeats of each character are released as training trials. The fifth is its Task 3 trial. Which pass is missing is random per recording (checked: 19-21% agreement between recordings, 20% expected by chance).
- Task 2 is a fifth session: 2,748 groups of four trials, one character per group.
- Trials follow each other without a gap, so activity runs over from one trial into the next, and slow activity lasts 8 to 12 trials.

## Method

1. **Inside-trial networks** (`nce5.py`). A contrastive network learns which late activity belongs to which following activity within single trials. No order, no labels.
2. **First order** (`passchain.py`, `joint.py`, `relearn.py`, `joint2.py`). The network scores "B follows A" between trials. A link between two characters is supported by eight recordings. Message passing alternates between links and the pass of every trial.
3. **Boundary networks** (`bnet.py`, `bnet2.py`). Networks trained on the recovered neighbours, including the session's own known pairs and the Task 2 session. Eight folds of characters keep every score honest.
4. **Task 3 decoder** (`ctxdec.py` to `ctxdec7.py`). Each character has one gap left in each recording. A trial is matched to a gap by the previous trial, the next trial, a linear model of the surrounding 120 trials and the usual response, and our image decoders. The assignment is one to one, and unknown neighbours enter as beliefs.
5. **Refinement loop** (`gen.sh`). The decoder also re-estimates the pass of every known trial. Then `links7.py` re-estimates all links from ten recordings and `oneway.py` makes each pass a single sequence. Networks are retrained on the result.
6. **Task 2** (`groups2.py`). Same evidence, with the group as the unknown: all four trials must fit one character in four different passes.
7. **Images**. Certain answers are the plain character. Uncertain ones are drawn by the generator of EXP252.

## How it was checked

- **Rehearsal.** In every labelled recording, the labels of 20% of the fourth repeats were hidden and those trials were put among the Task 3 trials. The order was recovered without them, and the answers were compared with the truth. These trials take no part in training or tuning of weights.
- The rehearsal is harder than the real task: it hides a fifth more trials, so its order and passes are less certain.
- **Task 2 rehearsal.** A labelled session with hidden labels and shuffled groups, started from an artificial decoder of the same quality as the real one: 24% to 95% named right on the weakest mouse 2 session, 12% to 100% on mouse 1.
- **Shuffled order control.** With random links the Task 2 solver gains nothing (8.7% stays 8.7%).
- **Held-out groups without labels.** For 10% of the real Task 2 groups of mouse 2 the image evidence was hidden. The characters the order gave them agreed with their own image evidence by 4.3 bits; with shuffled groups by -2.8 bits. With the refined order used in the submission: 5.2 against -5.2.

## Results on held-out Task 3 trials

Share of hidden trials named right (chance 0.04%). OCF from the glyph-by-glyph table. **Official scorer on the final images of all 4,392 hidden trials: 72.57** (mouse 1 88.9, mouse 2 56.3).

| Step | Mouse 1 | Mouse 2 | OCF, both |
|---|---:|---:|---:|
| Our image decoders alone (EXP252) | | | 25.4 |
| First order decoder (`ctxdec`) | 75.7% | 34.1% | 61.7 |
| + networks trained on recovered boundaries (`ctxdec2`) | | 37.3% | |
| + previous character's response in the linear model (`ctxdec3`) | 72.1% after one round | 36.8%, more information per trial (6.46 to 6.52 bits) | |
| + own session and Task 2 session as training data (`ctxdec5`) | | 39.4% | |
| + pass of every known trial re-estimated, uncertainty kept (`ctxdec6`) | 81.9% | 44.0% | 68.2 |
| + links re-estimated, networks retrained (second round) | not run on its own | 48.3% | |
| + matching network in the last round (`ctxdec7`) | 86.8% | 48.6% | 72.7 |

Order quality in the rehearsal, against the links that are certain with all labels: right 97.0% to 99.3%, wrong 1.26% to 0.25%.

## Did not work, or did not matter

| Idea | Result |
|---|---|
| Image generator retrained on the new answers | 72.55 to 72.57 official OCF. It learned to copy the best character. The older generator gives 72.65 |
| Averaging two decoding rounds | Mouse 1 88.7 to 88.2, mouse 2 56.1 to 56.4 |
| Matching network on its own | +0.06 to 0.08 nats on unseen characters. The linear model already has nearly everything |
| Finer time windows for the response (11 instead of 6) | Slightly worse (3.85 against 4.07 nats) |
| Longer training of the boundary networks (900 steps) | Worse than 450 steps (2.32 against 2.39 nats): they overfit |
| Bigger or differently regularised boundary networks | Within 0.05 nats of each other |
| Adapting the image decoder to session 5 | Worse |
| Estimating slow drift with EM, or from the solver's own answers | No gain, or it confirmed its own mistakes |
| v10 images as extra evidence for Task 2 | No gain |
| Estimating a decoder's accuracy from its agreement with v10 | Said 92%, the truth was 73% |
| More than two rounds inside one decoder run | No further change |

## Engineering notes

- An exact QR factorisation on one processor core was the slowest step (minutes per recording). A randomised version gives the same scores (difference 0.03 on a spread of 3.7) in about a second.
- The Mac has 18 GB, of which a Docker virtual machine reserves 16 GB. The decoder was cut from 9.5 to under 4 GB: half precision, vectors read from disk on demand, single-precision ridge.
- One GPU job at a time. Two jobs slow each other down five- to tenfold.

## Submission

Submitted on December 24 at 16:41 UTC from version 4 of the private notebook `moranzavdi/siclink-task-3-fusion-generator-lb-63-180` (entry 60402933).
**Public LB 91.54087**, was 63.18019. The forecast was about 89 (86 to 91). Kaggle's output matched the local package in all Task 1 and Task 2 images and 99.95% of the Task 3 images.

The three tasks sum to 274.62. With Tasks 1 and 2 near 97 and 98, Task 3 is near 80 and not 73. A likely reason is that the rehearsal hides a fifth of the known trials, so a hidden trial has fewer known neighbours than a real test trial.
This split is an inference, not a measurement.

The best teams were at 98.2 to 98.5 the same day, so far more of Task 3 can be recovered. Our weak spot is mouse 2 (49% of hidden trials named right).

Hosts, December 24 (thread 772036): only the spike recordings may be used to recover the order, and everything must be reproducible. Their review of recent high scores (thread 771660) is still open.
