# EXP252-255: Task 3 decoder fusion and image generator (2026-12-22/23)

**Status: Task 3 improved. `exp252_v10_t3new` submitted 2026-12-23 (entry 60327705): public LB 63.18019, +0.143 over v10, implied Task 3 +0.428. This is below the 63.3-63.6 forecast below.** No cloud compute. `ALLOW_KAGGLE_SUBMIT` stays False.

## Result

Held-out setting: repeats 0-2 decode repeat 3, 4 sessions x 2,748 glyphs x 2 mice = 21,984 trials, exact OCF.

| Task 3 | Mean | Mouse 1 | Mouse 2 |
|---|---:|---:|---:|
| Our new decoders, best glyph as output | 25.233 | 28.414 | 22.052 |
| Same decoders, generated image as output | **26.284** | 29.238 | 23.330 |
| v10 live Task 3, as reported by its author | 25.643 | | |

- Generated image vs best glyph: +1.051 (95% 0.951 to 1.150). It is not worse in any confidence band.
- Official CPU scorer on 1,600 random trials of the same images: 26.184, gain +1.172, z 7.8. Largest CPU-GPU difference 0.06.
- Repo packaging rule (two folds, official scorer, vs EXP70): 22.411 -> 24.307, +1.896, 95% 1.669 to 2.129, z 16.3. That is the first NeuroCLIP fusion alone.

## Packages (both 30,200 rows, read back and compared pixel by pixel)

| Folder in `submissions/` | Tasks 1 and 2 | Task 3 | sha256 of `kaggle_submission.zip` |
|---|---|---|---|
| `exp252_v10_t3new` | published v10 images | new decoders + v10 images as evidence, generated output | `5a76527c...70c9e97` |
| `exp252_ours_t3new` | our EXP243 images | new decoders only, generated output | `d4403647...5c8a3ef` |

Expected public LB for `exp252_v10_t3new`: about 63.3 to 63.6, against 63.04 for v10. This is an estimate: a Task 3 gain of 0.6 to 1.3 in
validation, divided by three, times the author's validation-to-LB ratio of 1.28.

Not measured directly:
- The packaged Task 3 also uses NeuroCLIP models trained on all four repeats, and (first package) the v10 images. Neither can be scored on held-out trials.
- The author's 25.643 comes from their own validation. We cannot rerun it because v10 ships no weights.

Reproducibility: the organisers said (thread 767644) that reusing another team's predictions without being able to reproduce them does not
meet the prize standard. `exp252_v10_t3new` contains such predictions. `exp252_ours_t3new` does not.

## What was added, in order of value

| Step | Held-out Task 3 (approximate table until the last two rows) |
|---|---:|
| EXP70 + CNN fusion | 23.18 |
| + NeuroCLIP seed 0 with micro-gaze | 24.40 |
| + CrossMouse encoder | 24.77 |
| + learned OCF table for choosing outputs (`table2.py`) | 24.90 |
| + NeuroCLIP seed 1 trained with the Task 1 trials | 25.17 |
| + CrossMouse seed 1 with the Task 1 trials | 25.23 (exact) |
| + image generator | 26.28 (exact) |

- **NeuroCLIP** and **CrossMouse** are ports of the v10 author's Apache-2.0 code to Apple GPU. Trained here from scratch.
- **Task 1 trials as extra classes**: 340 more characters x 20 trials, labelled by our EXP243 answers refined across sessions
  (`self_label.py`, no v10 input). This is transductive. Top-1 rose in all 8 recordings (5.15% to 5.77%, and 2.44% to 2.73%); part of that may be seed variation.
- **Learned table**: boosted trees on stroke-similarity features. On left-out glyphs, correlation with exact OCF 0.905 -> 0.933; picks +0.172 exact OCF (95% 0.033 to 0.306).
- **Generator** (`synth.py --v2`, 295k parameters): turns a posterior into the image with the highest expected OCF. It is trained on
  posteriors only and never sees a label. Giving it the best glyph and an average of similar glyphs removed the earlier loss on confident trials.
- **All-repeat models**: on the real test trials they agree better with our independent decoders than the three-repeat models
  (1.78 vs 1.64 bits, and 1.44 vs 1.35). On held-out trials this measure ranks NeuroCLIP models correctly.
- **v10 images as evidence**: with a stand-in decoder on held-out trials the gain was +0.27 with the weaker fusion and only +0.05 with the final one.

## Checked and dropped

| Idea | Result |
|---|---|
| Task 1: change v10 answers | Cross-session templates back v10 over ours 33:2 and 143:12. Two stable corrections in 2,720 |
| Task 1: wrong characters in the v10 gallery (EXP255) | Against 1,714 candidates, CrossMouse ranks 38 of the 40 inferred characters first and NeuroCLIP 32; each is first for at least one. Where our gallery differs (3 characters) both prefer v10 |
| Task 2: add our scores to the v10 picks | Loses 0.6 OCF on held-out days, worse on 8 of 8 |
| Task 2: add NeuroCLIP | v10 Task 2 already contains five seeds. A single model scores about 39.6 there against 50.8 for the author's fusion |

EXP255 used v10's own trial grouping, so it tests the character identities, not the grouping.

## Files

- `scripts/exp252_neuroclip_t3/`: `nc.py`, `cross.py` (training), `deploy.py` (test scores), `fuse4.py` (held-out fusion), `final2.py`, `final3.py` (test posteriors),
  `table2.py`, `synth.py`, `synth_eval.py`, `official_subset.py`, `package.py`.
- `scripts/exp254_t1_cross_session/`, `scripts/exp255_t1_gallery/`: Task 1 and 2 checks.
- Environment: `/Users/mz/.venvs/siclink/bin/python`.
- Exact OCF table: `ocf_table.py build`, resumable, output `runs/exp252_neuroclip_t3/ocf_partial.npy`. It now matters less, because the
  generated images replaced glyph picks. It still feeds the generator's best-glyph input and the soft training targets.

## Next

**First: reopen presentation-order recovery (EXP251).** On 2026-12-23 the host confirmed that inferring the order solely from the released
recordings is permitted (thread 770969). The same day ten teams were above 80 on the leaderboard, with the top at 97.46. Single-trial decoding
does not reach that, so order recovery is the likely explanation, though no team has said so. EXP251 used a simple template decoder; the
decoders here are much stronger. The host is also reviewing recent high scores and may adjust the rules (thread 771660).

Smaller steps:

1. More NeuroCLIP seeds and the `pow75` transform trained on all repeats. Extra CrossMouse seeds add little (+0.07).
2. Longer generator training: the last 2,500 steps still gave +0.12.
3. Task 2 is the largest remaining gap for a team-built entry. It needs NeuroCLIP trained with one session left out, plus the EM step.
