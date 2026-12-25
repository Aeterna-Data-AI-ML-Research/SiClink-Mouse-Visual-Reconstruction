# EXP259: overnight research (2026-12-24/25)

**Status:** in progress. Nothing submitted. Code: `scripts/exp259_overnight/` and new files in `scripts/exp256_order_v2/` (`arnet2.py`, `arnet3.py`, `arpair.py`, `arbp.py`, `t2fuse.py`).
Outputs: `runs/exp259_overnight/` and `runs/exp256_order_v2/` (not committed). Large temporary files: `/tmp/siclink259` (rebuilt by `t1s.py` in 8 minutes).

## 1. Task 1 shares its presentation order too

**Result in one line:** the 6,800 Task 1 trials of a recording were shown in one random order that is the same in all eight recordings. The order alone names 94 of 94 hidden groups of mouse 1 and 191 of 194 of mouse 2, each time in a recording that did not help to build the order.

EXP257 had left this open. Its test could not tell a shared order from characters that look alike to the neurons.

### How it was settled

| Step | Script | Result |
|---|---|---|
| Split-half test. Look-alike characters agree within one recording as well as between two; a real succession happens once per recording, so only a shared order agrees between recordings alone | `t1split.py`, `t1mask.py` | Between recordings of mouse 1: Task 1 +0.017 to +0.030. Control without successions: +0.0001 to +0.001 |
| Follow one chain of characters through all eight recordings at once | `t1chain.py` | 114 units of evidence after 12 steps, 0.4 with scrambled names |
| Whole sequence by beam search | `t1seq.py` | 6,802 places, 338 of 340 characters with exactly 20 shows |
| Skipped trials put back | `t1repair.py` | 6,628 of 6,800 places in solid pieces, 14.7 units per link |

The earlier "random characters" control of EXP257 was flawed: 199 of its pairs really do follow each other in the training order. With those masked it drops to zero.

Neighbour scores come from the 16 `r2` networks of EXP256. They were trained on training characters only and never saw a Task 1 trial.

### What it gives

| Check | Result |
|---|---|
| Groups with hidden picture evidence, named by the order alone, all eight recordings | 571 of 571 right. **Too optimistic for mouse 2:** the judged recording had helped to build the sequence, and the beam search fits its noise |
| **Strict check:** sequence built without mouse 1 session 1 and mouse 2 sessions 1 and 3, those three then named | mouse 1: 94 of 94. Mouse 2, sessions 1 and 3: 77% and 65% in the first version, 92% and 65% with the match inside a group no longer fed back and the order at full weight |
| **Leave-one-out:** sequence built from the other seven recordings, then the eighth is named (`t1loo.sh`). This is how the final mouse 2 answers are made | **191 of 194 (98.5%)**: 47 of 47, 57 of 57, 35 of 37, 52 of 53 |
| Same with a shuffled sequence | 0 of 57 |
| Mouse 2 groups that change their name against the submitted answers | 12, 8, 6 and 9 of 340 (2.6%). Mouse 1: none |
| Known characters found among all 1,714 candidates from the joined responses (`t1pick.py`) | 299 of 300 |
| The 40 rare characters | first pass: 𤣳 by 玨 and 蚉 by 妾, 3 to 4 of the 40 expected to be wrong. Replaced by the third view below |

The new answers are in `runs/exp257_t1_clean/t1_order.npz`. 98.4% of the images are the same as in the submitted version. Final run: `t1loo.sh`, `t1final.py` (mouse 2 from `t1loo_*`, mouse 1 from `t1place_*`), `t1pick.py`.

### Is it allowed?

Same ground as Tasks 2 and 3: host statement in thread 770969 (order inference from the released recordings alone is permitted) and 772036 (only spike recordings, fully reproducible).
We use spike times, unit numbers and labels, no file order, ids or timestamps.

### Traps

- The beam search compares chains of equal length, so it gains by skipping a trial that fired little. About 7% of the places were skipped and piled up at the end.
- Repeating the exchange between trials and places made the placing less certain. One pass is used.
- Placing single trials: about 70% settled for mouse 1, 10 to 20% for mouse 2. Groups are far easier than trials because 20 trials vote.

Weight of the order against the pictures: 0.25, 0.5, 1 and 2 were tried on the strict check. 1 had the best log-probability on session 1 (-0.33; 2 was not run there) and on session 3 (-0.89, against -1.63 at 0.5 and -1.70 at 2; 0.25 was not run there), and it is the value theory gives.

## 2. Task 2 with the new networks

A group of Task 2 is four trials of one character. The spike-prediction network scores every trial in the open gaps of the likely characters; the four scores vote (`arnet2.py query=`, `t2fuse.py`).
Rehearsal: mouse 2 session 3 treated as Task 2, network trained without its labels, weights fitted on one half of the groups and judged on the other.

| | Uncertain groups (829) right | Wrong of all 2,748 |
|---|---:|---:|
| Before | 84.4% | 129 |
| With the network | **97.9%** (+13.5 +- 1.2) | 17 |
| Scrambled control | 84.4% | 129 |

"Uncertain" means below 0.8. Above 0.8 none of the 1,919 rehearsal groups was wrong.
The real session of mouse 2 was already more certain: 206 groups below 0.8, about 25 expected errors at the error rates of the rehearsal. Expected gain about +0.1 on the leaderboard. Mouse 1 has 3 such groups and is left alone.
Real run (`real2.sh 5.25,1.4`, writes `groups_mice2_5_q.npz`): 38 of the 206 answers changed, their certainty 0.59 to 0.98. The answers now use 2,747 different characters instead of 2,729 (2,748 would be perfect).

## 3. Task 3

All numbers: hidden trials of the rehearsal, share right gap by gap (`argapfuse.py`), mouse 2, decoder alone 48.5%.

| Addition | Alone | Added to the six networks of EXP258 (55.1%) | Verdict |
|---|---|---|---|
| Plain network `s0`, for comparison | 52.8% | part of the six | |
| Character shape as input (`v0`) | 52.6% | 54.9% | no gain for mouse 2 |
| One network for both mice (`j0`) | 53.0% | 54.9% | no gain |
| Both mice and shape (`jv`) | 52.7% | 54.9% | no gain |
| The same with a second round: 90% certain answers become training data (`jp`) | 53.3% | 55.1% | no gain in the set |
| The same as `jv` with a larger network (`jb`) | 53.4% | 55.2% | +0.1, within noise |
| `jv`, `jp` and `jb` together | | 54.8% | no gain |
| Task 1 trials as extra training data (`a0`, `arnet3.py`) | 52.4% | 54.8% | no gain (mouse 1: 88.4% alone, 88.9% in the set against 88.7%) |
| Pairs of unknown neighbours scored together (`arpair.py`, `arbp.py`), with `v0` | | 54.55% with and without | no gain |

Mouse 1 (decoder 86.8%, plain network 88.3%, four networks of EXP258 88.7%): `j0` 88.3%, `jv` 88.4%, `jp` 89.0%, `jb` 88.6% alone; `jv`, `jp` and `jb` added to the four: 89.1% (+0.4, within noise).
Differences of a few tenths of a point are a handful of trials and count as no change.

**Why pairs do not help:** the pair scores are right (`paircheck.py`: the true neighbour beats the others by 2.75 +- 0.45 nats on 110 pairs with known truth), but neighbours the decoder is fairly sure of are already filled in,
and EXP258 showed that mouse 2 stays at 55% even when all neighbours are known. The limit is what a single trial gives away.

### A better input: the response predicted from the image

`templ.py` measures how much of a character's true response each estimate captures (evidence per trial, judged on repeat 3, which none of the estimates has seen):

| Estimate | Mouse 2 | Mouse 1 |
|---|---:|---:|
| Average of about 15 trials, raw | 16% | 14% |
| The same, optimally cleaned | 54% | 39% |
| Predicted from the image, two clean image models and image kernel | **74%** | **62%** |
| The same with all stored image models (leak, see below) | 77% | 64% |

The networks so far had only the average. `arnet4.py img=1` adds the image-predicted response of the character and of the one before it (cross-fitted, a character's own trials never enter).
More image features, curved kernels, lower rank and mixing in the average (`templ2.py`) all give 75 to 79% for mouse 2, so there is little left to win in this estimate.

First such network (`i0`, mouse 2, same settings as `s0`): 53.7% alone against 52.8%, evidence 8.26 bits against 8.18. Added to the six of EXP258: 55.2% against 55.1%.

### A running rhythm in the spike times?

`phase.py`: if mains hum, screen refresh or breathing ran on from trial to trial, its phase would mark a trial's place. Tested at 2 to 1000 Hz on pairs of trials 1, 2, 5 and 20 steps apart, one recording per mouse.
Above 20 Hz there is nothing (largest z 2.5 to 3.2, random pairs reach 2.8). Below 20 Hz neighbours are linked (z 2 to 10), which is the slow brain state the networks already use. Closed.

### A leak in the first run of these networks (found December 25, 05:40)

`t2_ad_{mouse}.npz` holds image embeddings of three (mouse 1) or four (mouse 2) NeuroCLIP models. The ones named `full_*` were trained on all four repeats, so also on the hidden repeat-3 trials of the rehearsal.
The decoder of EXP256 uses only the two clean ones; the first version of `arnet4.py` used all. Measured with `templ_clean.py` (mouse 2): `full_*` models capture 81% of the response on repeat 3, clean ones 69%.
Everything in the next section is therefore too good and must not be quoted, and so are the numbers of `i0` above. The files are in `runs/exp256_order_v2/leaky_exp259`.
`arnet4.py` now takes the clean models only; rerun: `clean1.sh`.
Not affected: the submitted version, EXP258, Task 1, Task 2 and all networks without `img=1`.

### Withdrawn: result of the full image-informed set with the leak (`overnight4.sh`)

| Named right, no matching | Mouse 2 | Mouse 1 |
|---|---:|---:|
| Set of EXP258 (6 and 4 networks) | 55.1% | 88.7% |
| Forward `i0` / its second stage `if0` | 53.7% / 54.6% | 88.7% / 88.4% |
| Backward `ir0` / its second stage `irf` | 53.8% / 54.5% | 88.6% / 88.3% |
| These four together | **56.4%** | **89.1%** |
| Four plus the larger `i2`, `if2` | **56.7%** | not trained |
| All of them plus the set of EXP258 | 55.8% | 89.0% (four plus four) |

| Official OCF on hidden trials, plain characters, with matching (`assign.py save=b6`, `ocfquick.py`) | Submitted (EXP256) | EXP258 | Now |
|---|---:|---:|---:|
| Mouse 1 | 88.86 | 91.59 | 92.27 (+0.68 +- 0.31) |
| Mouse 2 | 56.23 | 61.71 | 63.69 (+1.98 +- 0.41) |
| Task 3 | 72.55 | 76.65 | **77.98** |

The old networks are left out from here on: adding them back makes both mice slightly worse. Weights (strength, network): mouse 2 1.0 and 0.2, mouse 1 1.05 and 0.3.
Real decode: `real5.sh` (writes `ctx_r5_*`), with the new Task 2 answers of mouse 2 (`_q`) as known trials.

Stopped to free the graphics chip and not run: pairs with two joint networks (rest of `overnight2.sh`), second stage for the plain networks (`overnight3.sh`).

## Incident

At about 22:13 on December 24 the folder `~/.venvs` disappeared together with parts of `~/.cache`. No script of ours touches them. The real decode stopped and was resumed from its finished parts.
`scripts/exp259_overnight/env.sh` rebuilds the environment from packages saved in `runs/exp259_overnight/wheels`. Versions now: Python 3.11.15, torch 2.16.0, numpy 2.4.6, scipy 1.17.1.


## Task 1: a third view and one wrong name (December 25, morning)

**What was added.** `scripts/exp257_t1_clean/t1third.py`: Gaussian-process regression from picture features to the average response of a character, learned on the 2,748 training characters (about 19 trials each)
and the known Task 1 characters of other folds (80 trials each, joined by the shared order). Picture features: NeuroCLIP seed 0 (never saw a Task 1 answer) and blurred pixels with edge directions.

**What it found.** 299 of the 300 known characters were right among 1,714 candidates, but 爸 failed in both mice by a large margin. `t1swap.py` then named all 340 groups at once instead of the 40 rare ones only:
the group called 爸 shows 弜, and the group called 妾 shows 爸. The wrong name had been there in the submitted version too (as 爸 and 蚉). One bad known character had also spoiled the weights of the views.

| Measure on the 300 known characters, 1,714 candidates | Before | After |
|---|---:|---:|
| Right, all views, weights fitted on other characters | 0.987 | **1.000** |
| Log-prob of the right character | -0.120 | **-0.003** |
| Rare characters expected to be wrong, if the scores are honest | 3 to 4 | **0.1 to 0.2** |

**Controls (`t1hide.py`).** 30 known characters at a time hidden among the rare candidates: 300 of 300 found again, no rare name changes. Mouse 1 alone names the same 40 rare characters; mouse 2 alone 35 of 40.
The only close call is 杄 against 䄭 (lead 1.9), two nearly identical pictures. Limit of the control: the response fits used the names of the other hidden characters.

**Against the submitted version:** 蚉 and 𤣳 left, 弜 and 玨 are new; 98.4% of the images are the same. Expected gain about 0.1 to 0.15 on the leaderboard for the characters, plus the renamed groups of mouse 2.
No outside answer was read for any of this.


## Dead ends of December 25, morning

| Idea | Script | Result |
|---|---|---|
| Windows of neighbouring trials overlap, so both would hold the same spikes | `overlap.py`, `overlap2.py` | No. 2,500 to 7,756 known borders per recording, all lags from -250 to +250 ms, both directions: no lag stands out. No refractory dip across the border either, so the windows seem to have a small gap between them |
| The third view of Task 1 (Gaussian-process template) as a single-trial score for Task 3, mouse 2 | `t3gp.py` | Template explains 4.7 units of energy on repeat 3 against 0.8 for the shrunk average, and the score alone puts the right gap first in 12% (each linear part of the decoder about 8%). Added to the full decoder its weight is 0: the information is already there |

**Outside check of Task 1, made after the answers were final (nothing fed back):** the 40 rare characters are exactly the 40 of the public v10 set, and 99.6% of the 2,720 images are the same (submitted version: 38 of 40, 98.1%). `check.py pool=1 file=t1_order`.


## Leak-free rerun of the image-informed networks, mouse 2 (`clean1.sh`, December 25, 06:12)

| Networks (hidden trials, 2,196) | Named right | Bits |
|---|---:|---:|
| Decoder alone (submitted) | 48.5% | 7.964 |
| Six networks of EXP258 | 55.1% | 8.308 |
| `c0` forward / `cf0` its second stage | 53.3% / 54.2% | 8.235 / 8.309 |
| `cr0` backward / `crf` its second stage | 53.4% / 54.2% | 8.261 / 8.324 |
| These four | 55.6% | 8.393 |
| The two second stages only | 55.9% | 8.398 |
| These four and the six of EXP258 | 55.7% | 8.381 |
| `cg0`: second stage on repeat 3 only | 53.0% | 8.231, worse, not used |

With matching (`assign.py save=b7c`: strength 1.0, network 0.2) 56.6% are named right. Official OCF of mouse 2: submitted 56.23, EXP258 61.71, **now 63.15** (+6.91 +- 0.61 against submitted). With the leak it had read 63.69.

Mouse 1, leak-free (clean2.sh, 06:43): c0 88.6%, cf0 88.4%, cr0 88.3%, crf 87.9%, these four 89.0% (10.667 bits; decoder alone 86.8%, 10.516). With matching (save=b7c, strength 1.05, network 0.275) 90.5%.
Official OCF of mouse 1: submitted 88.86, EXP258 91.59, now 92.00 (+3.14 +- 0.42 against submitted). Task 3, both mice: submitted 72.55, EXP258 76.65, now 77.58 (withdrawn value with the leak: 77.98).

## Learned weights instead of the plain average (December 25, 07:20)

`exp259_overnight/stack.py` (test) and `exp256_order_v2/assign2.py` (with the one-to-one matching). Every network gets its own weight and the five parts of the decoder may shift, softmax fit on hidden trials with a ridge towards the plain average.
In the rehearsal every recording is decoded with weights from the other three. Real data: weights from all four; the scales of all scores agree between rehearsal and real data within 7%.

| Mouse 2, hidden trials, with matching | Named right | Bits | Official OCF |
|---|---:|---:|---:|
| Plain average of the four new networks (b7c) | 56.6% | 8.377 | 63.15 |
| Learned weights, the same four (b8s) | 57.2% | 8.442 | 63.74 |
| Learned weights, these four and the six of EXP258 (b8) | **57.9%** | **8.466** | **64.16** (+1.01 +- 0.39) |

Mouse 1: eight networks with learned weights 91.87 against 92.00, no gain, so mouse 1 keeps the plain average of four. Weights that depend on time blocks or on unknown neighbours: no gain.
With a plain average the older networks did not help; with learned weights they do. Variety is worth more than another copy of the best network.

## Where mouse 2's errors come from (December 25, 07:15, `errors.py`, decode b8)

The true gap is ranked first for 57.9% of the hidden trials, second for 10.1%, third to fifth for 11.4%, sixth to twentieth for 10.3%, later for 10.2%.

| Neighbours of the true gap | Share of trials | Named right, mouse 2 |
|---|---:|---:|
| Both known | 49% | 67.9% |
| One unknown | 40% | 52 to 54% |
| Both unknown | 8% | 35.7% |

The quietest fifth of the trials is named right in 49%, the busiest fifth in 71.5%. Mouse 1 for comparison: 94.0% with both neighbours known, 80.5% with none.
So unknown neighbours cost more than the earlier paragraph "Why pairs do not help" suggests. The table overstates it, though: it looks only at the true gap. EXP258's fairer measure (the neighbours of the true and of the best wrong gap) gave one network 48% with 2 of 4 known and 60% with all 4.

## Better matching: belief propagation (December 25, 07:50, `bpmatch.py`, `exp256_order_v2/assign3.py`)

The decoder balanced rows and columns (Sinkhorn). That gives only a bound on the true matching probabilities. Belief propagation is closer to the exact answer: on 40 random 7 x 7 problems the mean error of the probabilities is 0.023 instead of 0.047.
Strength of the decoder part and of the network part chosen on three recordings, judged on the fourth.

| Hidden trials | Named right | Bits | Official OCF |
|---|---:|---:|---:|
| Mouse 2, balancing (b8) | 57.9% | 8.466 | 64.16 |
| Mouse 2, belief propagation (b9) | **58.7%** | **8.563** | **64.60** |
| Mouse 1, balancing, plain average (b7c) | 90.7% | 10.70 | **92.00** |
| Mouse 1, belief propagation, plain average (b9) | 90.4% | 10.777 | 91.80 |
| Mouse 1, belief propagation, eight networks with learned weights (b9w) | 90.7% | 10.786 | 91.91 |

The gain of mouse 2 over b8 (+0.44) is within the noise of the official score, the gain in bits is clear. Mouse 1 does not change.

## Dead ends of December 25, second part

| Idea | Script | Result |
|---|---|---|
| Sharper probabilities, stronger matching | `sharp.py` | best strength stays 1.0 |
| Slow drift of gaze and attention from trial to trial | `latent.py` | real but small: response strength shared by neighbours (mouse 2 variance +0.023, z 11.5; mouse 1 +0.043, z 22), picture shift z 3 to 8. Worth about 0.05 to 0.1 nats per trial at best, and the networks already see the neighbours |
| A patch of the picture per unit (Gaussian process with a window) | `rfgp.py` | explains 11.8% of the averages for left-out characters, whole picture 11.5%: no real gain |
| Predictions of the shared visual model of both mice as a further picture score | `crosspred.py`, `tmplab.py`, `t3gp.py cross=1` | the picture models do get closer to the true response (mouse 2: 76.6% of the reachable energy together, 72% before; mouse 1: 67% instead of 64%), but as a separate score it changes nothing (8.563 bits with and without) |

## Neighbours the decoder is only fairly sure of, and larger networks (December 25, 08:21)

`exp256_order_v2/arnet4b.py` (load a trained network, no training) scores the unknown trials again. Neighbours that are unknown themselves are filled in from decode b9 where its belief is 1/4 or more (before: 1/2 or more, from the older decoder).
Trying both hypotheses and blending them by the belief (`second.py`) gives the same result, so the simple version is used. A second round (from b11) gives nothing more.

| Mouse 2, hidden trials | Named right | Bits | Official OCF |
|---|---:|---:|---:|
| b9 | 58.7% | 8.563 | 64.60 |
| Four networks with refilled neighbours (b10) | 59.6% | 8.589 | 65.38 |
| b9 and the two larger networks c2, cf2 (512 wide) | 59.2% | 8.594 | |
| Both (b11), 12 networks | **60.6%** | **8.621** | **66.39** (+1.79 +- 0.40 against b9) |

More copies hardly help any more: five networks reach 8.621 bits, seventeen 8.639.

## The pass of the known trials was not sure enough (December 25, 08:30)

Which of the five passes a known trial belongs to had been estimated by the old decoder. For mouse 2 the belief that a hidden trial's true place is free at all was below .95 for 16% of the hidden trials (`passcheck.py`):

| Belief that the true place is free | Share | Named right |
|---|---:|---:|
| below .3 | 3.6% | 19% |
| .3 to .7 | 3.9% | 36% |
| .7 to .95 | 8.7% | 51% |
| above .95 | 83.9% | 66% |

Mouse 1: only 3% below .95. In the real data the free place is below .95 for 11 to 21% of the characters of mouse 2, and for 3 to 6% of mouse 1.
The networks can judge this much better, because the character is known and only five places compete (`arnet4b.py known=1`, `newpass.py`). They favour places they were trained on by about 4 nats (own place ahead by 20.8 nats on training trials, 16.9 on left-out ones),
so either 4 nats are subtracted there, or networks trained on one half judge the other half (`half.sh`). The check uses only the true place of the hidden trials.

Pilot with two existing networks and the 4 nats subtracted (passes `t1`): mean belief in the true place .935 -> .957.
Decoder alone from these passes: 48.6% -> 50.5% named right, 7.96 -> 8.06 bits. Matching on the old gap lists with the new free places, drawn together per character (`assign4.py free=t1`): 8.621 -> 8.659 bits.
Full version: `passes2.sh`.

Full version (08:55): four networks, each trained on one half and judging the other (`half.sh`), old belief with strength .5, networks .3 (passes `t2`): log2 belief in the true place -.211 -> -.152 (pilot -.182).
Decoder from these passes (`p2`): 50.1% named right, 8.09 bits (old passes: 48.6%, 7.96).
On the old gap lists with `free=t2`: twelve networks 8.664 bits, with the larger backward networks cr2, crf2 8.693; the four second-stage networks alone (cf0, crf, cf2, crf2) **61.4%, 8.691**. So only those four are needed.

**A flaw in the second stage:** it practises on trials that the first stage has already seen at their true places. On such trials the larger networks look much better (80% right for cf2, 63% for cf0) although they are equal on really hidden trials (54%): they practise partly on memorised answers.
Test: second stage only on the half the first stage never saw (`passes3.sh`, tags hf0, hrf1, hf1, hrf0).

`crossridge.py`: the image-predicted response that the c networks read gets better with the predictions of the shared visual model of both mice (trained on repeats 0-2 only). Share of the reachable energy on repeat 3: mouse 2 .673 -> .736, mouse 1 .612 -> .701. As a separate score it had changed nothing; test as a network input: `passes4.sh` (d0), together with 5 ms steps (e0) and a control without news (n0).

### Results of `passes3.sh` (December 25, 09:47), mouse 2, hidden trials, gap lists p2

| Networks | Named right | Bits | Official OCF |
|---|---:|---:|---:|
| b11: twelve networks, old passes | 60.6% | 8.621 | 66.39 |
| b13: cf0, crf, cf2, crf2 rescored with the better passes | **62.0%** | **8.795** | **67.57** (+1.18 +- 0.52) |
| b15: second stage only on the half the first stage never saw (hf0, hrf1, hf1, hrf0) | 58.7% | 8.609 | 64.37 |
| b16: both sets | 61.9% | 8.798 | 67.41 |

Single networks with the better passes: cf0 56.1% (before 54.2%), crf 55.5%, cf2 55.9%, crf2 56.9%.
**Dead end:** practising only on unseen halves. Each network sees only half of the data in its first stage, and that costs more (8.36 against 8.48 bits alone) than the clean practice gains.
Task 1 trials as extra data were checked again and stay closed: `a0` reaches 47.0 nats on unseen trials, the same network without them 47.9.

### New information instead of more copies (`passes4.sh`, 10:04), mouse 2, first stage only

| Network | Named right alone | Bits alone | Added to the four of b13 (8.795) |
|---|---:|---:|---:|
| n0: control, like c0 but trained on the better passes | 55.1% | 8.416 | 8.796 |
| d0: with the shared visual model in the image input | 55.6% | 8.436 | 8.800 |
| e0: 5 ms steps instead of 10 | 56.4% | 8.459 | 8.809 |

Training again on the better passes gives nothing (n0 against c0 rescored: 8.416 and 8.412), so networks trained on the old passes can be kept and only rescored. Finer time steps give the most. Next: both together with the second stage (`passes5.sh`, g0 to grf).

Choice of the drawn character (`choose.py`, b13): always the likeliest, the expected score at any certainty, sharper or flatter beliefs: all within 0.03 of the present rule or worse. A wrong answer still earns 14.7 on average. Closed.

### Forum topic 769644 (host's white paper) and SiClink's GitHub, read December 25, 10:30

- No new recordings, eye positions, wheel speed or LFP for this competition. The retrieval code there (SOPHON, MIT licence) solves another problem (different neurons in every session, natural images of the Allen Institute with many repeats); our neurons are the same in all recordings.
- Claim of a participant, tested with `silence.py`: pauses of 50 ms or more in which all neurons are quiet. True, but rare: mouse 2 0.04 to 1.0% of the trials (recording 2 most), mouse 1 0 to 0.2%; with shuffled spikes 0. Hidden trials with a pause of 30 ms or more are 0.8% of mouse 2 and are not named worse. No lever.
- Eye movements: `latent.py` had looked for them in the spikes (shared by neighbouring trials, small).

**10:31, first network with 5 ms steps and the shared visual model, second stage (gf0), mouse 2:** 8.551 bits alone; added to the four networks of b13: 62.6% named right, 8.836 bits (b13: 62.0%, 8.795). gr0 and grf still training.

### December 25, afternoon: applied to the real data

| Real decode | Networks | Certainty per recording | Submitted version |
|---|---|---|---|
| f2, mouse 2 | b13 recipe: Rcf0P, RcrfP, Rcf2P, Rcrf2P, passes q3 / t3 | .646 .636 .656 .755 | r2 |
| f1, mouse 1 | b13 recipe: Rcf0P, RcrfP, Rc0P, Rcr0P, equal weights | .898 .987 .939 .981 | r2 (first better decode r9: .844 .946 .879 .939) |

Rehearsal scores of these recipes: mouse 1 93.00, mouse 2 67.57 (submitted 88.86 and 56.23). Scripts: `real9.sh`; next `real10.sh` (5 ms networks for the real data of mouse 2, rehearsed as b18 = 68.17; then the rehearsal of the same for mouse 1).

**Dead end, `drawmix.py`:** drawings adjusted for the best expected score over the 16 likeliest characters (the method that gives +2 to +3 in Task 4). On hidden trials of mouse 2 below 90% certainty: +0.03 +- 0.02 from the single character, +0.06 +- 0.06 from the average of the likely ones, +0.02 for all trials.
Here the true image is one of the candidates and an exact match scores 100, so naming one character is already the best choice.
