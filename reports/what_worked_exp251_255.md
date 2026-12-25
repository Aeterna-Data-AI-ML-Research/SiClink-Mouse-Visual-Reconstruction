# What worked and what did not: EXP251 to EXP255 (2026-12-22/23)

Public LB went from 63.03739 (v10 rebuild) to **63.18019** (entry 60327705). Only Task 3 changed, so Task 3 rose by about 0.43 OCF.
"Held-out" means repeats 0-2 decode repeat 3, 21,984 trials, unless stated. Details: `exp251_presentation_order_2026-12-22.md` and
`exp252_task3_neuroclip_generator_2026-12-23.md`.

## Worked

| What | Evidence | Status |
|---|---|---|
| NeuroCLIP added to our Task 3 decoder | Two-fold, official scorer, vs EXP70: 22.411 -> 24.307, +1.896, z 16.3 | In the submission |
| CrossMouse encoder as another decoder | 24.40 -> 24.77 (approximate table) | In the submission |
| Second NeuroCLIP seed, trained with the Task 1 test trials as extra classes | 24.90 -> 25.17. Top-1 up in all 8 recordings, part of it may be seed variation | In the submission |
| Learned OCF table for choosing the output character | +0.172 exact OCF, 95% 0.033 to 0.306 | In the submission |
| Image generator given the best glyph as an input | 25.233 -> 26.284 exact, +1.051, 95% 0.951 to 1.150 | In the submission |
| Fine-tuning the generator on held-out and test posteriors | +0.119, better in 8 of 8 recordings | In the submission |
| NeuroCLIP trained on all four repeats | Test trials only: agrees better with independent decoders (1.78 vs 1.64 and 1.44 vs 1.35 bits). No true score possible | In the submission |
| Apple-GPU copy of the official scorer | Same scores as the official CPU scorer: 384 gray images identical, 1,600 images max difference 0.06 | Tool |

## Small or unproven

| What | Evidence |
|---|---|
| v10 images as extra evidence | +0.27 with a weaker fusion, +0.05 with the final one, measured with a stand-in for v10 |
| Second CrossMouse seed | +0.07 |
| Micro-gaze rescoring | 24.270 against 24.307 without it: no gain on two folds |
| Exact OCF table | Still building. Matters less now that outputs are generated |

## Did not work

| What | Result | Why, as far as we know |
|---|---|---|
| Recovering the exact presentation order (EXP251) | Order is shared by all sessions and both mice, but links gave +0.15 and +0.11 points of top-1, which is noise | The decoder naming the neighbours was a simple template model at 9% and 5% top-1 |
| Trusting the EM's own confidence (EXP251) | Hundreds of links at p > .95 had no support in an unseen session | The EM can convince itself of noise |
| Repeat-to-repeat pattern in the raw data (EXP253) | Nothing usable | |
| Task 1: correcting v10 answers (EXP254) | Sessions back v10 over ours 33:2 and 143:12. Two stable corrections in 2,720 | v10 Task 1 is close to solved |
| Task 1: first cross-session map (EXP254) | 2-8% on known glyphs, discarded | Badly conditioned fit. A reduced-rank map fixed it (18-30%) |
| Task 1: finding wrong characters in the v10 gallery (EXP255) | CrossMouse ranks 38 of 40 first, NeuroCLIP 32; each is first for at least one | No clear error to fix |
| Task 2: our scores added to v10 picks (EXP254) | -0.6 OCF, worse on 8 of 8 held-out days | The picks already contain the stronger decoder's knowledge |
| Task 2: estimating accuracy without labels (EXP254) | Said 0.94, truth 0.10 to 0.37 | Both decoders read the same spikes, so their errors agree |
| Image generator, first version | -0.15 against the best glyph overall | It blurred confident trials. Showing it the best glyph fixed this |
| Forecast for the submission | Predicted 63.3 to 63.6, got 63.18 | See below |

## The forecast error

Our held-out 26.284 was compared with 25.643, a number the v10 author reported for their own validation, and then multiplied by the author's
validation-to-LB ratio of 1.28. The held-out gain was 0.64 or more and the LB gain was 0.43, a ratio of at most 0.67.
**Rule from now on:** do not apply another team's ratio, and treat a comparison with a number we cannot rerun as weak evidence.

## Working rules learned

- One heavy job at a time. This Mac swaps, and a fusion script that held 3 GB took 25 minutes instead of 4.
- Load feature tables into memory. Random reads from the external drive stalled one fit completely.
- Check the label source before calling a result independent of v10. (Done: the extra Task 1 labels come from our own EXP243.)
- Verify row order against an independent source before packaging: 55-59 OCF to v10 picks when aligned, 13-15 when shuffled.

## Notebook

`kaggle_kernels/siclink-task3-fusion/` holds the source of the private notebook `moranzavdi/siclink-task-3-fusion-generator-lb-63-180`.
It rebuilds the submission from the public v10 dataset and our private decoder scores in 11 minutes on Kaggle CPU.
Against the scored package: Tasks 1 and 2 identical, Task 3 99.48% identical pixels, 6 images visibly different (near-ties).
To change it: edit `siclink_task3_fusion.py`, run `build_notebook.py`, then `kaggle kernels push -p .`. `build_bundle.py` rebuilds the dataset.

## Next

Reopen order recovery with the EXP252 decoders, after the exact table build finishes. The host allows inferring the order from the released
recordings (thread 770969, 2026-12-23). A review of recent high scores is under way (thread 771660), so the rules may still change.
Judge it only on an unseen session, against reversed and scrambled controls.

## Update, December 24: EXP256 and EXP257 (LB 91.54)

The order was recovered and lifted the LB from 63.18 to **91.54087**. What worked and what did not is in
[EXP256](exp256_presentation_order_solved_2026-12-24.md) (order, Tasks 2 and 3) and [EXP257](exp257_task1_clean_2026-12-24.md) (Task 1 without outside predictions).

- Worked: end-of-trial to start-of-trial matching over ten recordings, drift to separate the five passes, networks retrained on the recovered neighbours, matching each trial to the one gap its character has left.
- Little or nothing: drawing images for uncertain answers (72.55 to 72.57), averaging two decoding rounds.
- Process: check the forum before every submission. Two host rulings of the day mattered. Check the source of every asset for credits: the font recipe, the character table and the two-part rule came from Bowen1314.
