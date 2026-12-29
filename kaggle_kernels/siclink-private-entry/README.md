# SiClink: presentation order and novel glyphs, inputs for all four tasks

Precomputed inputs of the notebook *SiClink | All Four Tasks | LB 110.87*, which writes the 30,800 images of all four tasks of the
[SiClink Mouse Visual Reconstruction BCI Challenge](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge) on a Kaggle CPU in a few minutes. It scored **110.87** on December 25, 2026. The version before it (Tasks 1 to 3 only) scored 91.54 on December 24; it is still there as an older version of the notebook, with [its own dataset](https://www.kaggle.com/datasets/moranzavdi/siclink-presentation-order-data).

## Context

Two mice looked at Chinese characters while neurons in their visual cortex were recorded. The task is to draw the character of each test trial from 250 ms of brain activity.

The characters were shown in one fixed order, the same in every recording. The released trials are shuffled, but the start of a trial still carries the end of the trial before it.
Matching ends to beginnings over ten recordings recovers the order. A test trial can then be named by *where it fits*, not only by what its own activity looks like.

Task 4 shows shapes that are in no list. There we predict how the neurons respond to a picture, ask which pictures explain the measured response, and draw the image with the best expected score.

The steps that need hours (networks, order, decoding, drawing) ran on a Mac and on a rented GPU. Their results are stored here.

## Content

Characters are numbered 0 to 2,747 as in the competition's `train/pictures.npz`. Recordings go mouse 1 sessions 1 to 4, then mouse 2 sessions 1 to 4.

| File | What it is |
|---|---|
| `presentation_order.csv` | The recovered order as a table: five passes of 2,748 characters |
| `rehearsal.csv` | Test of the Task 3 method on hidden training trials, one row per recording |
| `rehearsal_task4.csv` | Test of the Task 4 method on 343 training characters kept out of every model |
| `order.npz` | The same order for the notebook. `next_character` int16 [5, 2748] and its `certainty` float16; `pass_of_trial` int8 [8, 2748, 4] and `pass_certainty` float16: in which pass each training trial was shown |
| `answers_task1.npz` | The 340 unseen characters: `images` uint8 [340, 64, 64], `chars`, and per recording `*_ids`, `*_p` float16 [340, 340] (probability of each character for each group of 20 trials), `*_choice` int16 |
| `order_answers_task2.npz` | Per mouse: `*_ids`, `*_top` int16 [2748, 64] (the 64 likeliest characters), `*_p` float16 (their probabilities) |
| `order_answers_task3.npz` | The same for each of the 8 recordings, one row per test trial |
| `answers_task4.npz` | `ids` [600] and `images` uint8 [600, 64, 64]: our finished drawings of the new shapes |
| `similarity.npy` | float16 [2748, 2748]: expected OCF score (0 to 100) of drawing character *row* when the truth is character *column* |
| `rehearsal.json` | The rehearsal numbers as the notebook reads them |
| `reference.npz` | A check of the notebook's output: `character` int16 [30200], the number of the character submitted for each sample of Tasks 1 to 3 (Task 1: 0 to 339, Tasks 2 and 3: 0 to 2747) |
| `source_code.zip.bin` | Python source of every step behind these files, with a guide (`HOW_TO_RUN.md`) and the Apache-2.0 notice for the parts taken from v10. A normal zip file: remove `.bin` and unpack it (the ending keeps Kaggle from splitting it into about 700 files) |
| `MANIFEST.json` | Size and SHA-256 of each file |

### Columns of `presentation_order.csv`

| Column | Meaning |
|---|---|
| `pass` | Which of the five passes, 1 to 5 |
| `run` | A pass is cut into runs where a link is less than 50% certain. 1 is the longest run |
| `position` | Place in the run, starting at 1 |
| `character_index` | The character shown there, 0 to 2747 |
| `next_character_index` | The character shown next, empty at the end of a run |
| `link_certainty` | Estimated probability that this next character is right, 0 to 1 |

### Columns of `rehearsal.csv`

| Column | Meaning |
|---|---|
| `recording` | Mouse and session |
| `hidden_trials` | Number of training trials whose label was hidden |
| `named_right_percent` | Share of them that got the right character (chance is 0.04) |
| `ocf` | Mean official OCF score of the submitted characters, 0 to 100 |
| `ocf_picture_only` | Approximate mean OCF of our decoders without the order |

### Columns of `rehearsal_task4.csv`

| Column | Meaning |
|---|---|
| `step` | Version of the method tested in this row |
| `mouse_1`, `mouse_2` | Mean official OCF score over the 343 characters, 0 to 100 |

## How to use

Attach this dataset and the competition data to a notebook, or copy the notebook above and press *Run all*. To read the files yourself:

```python
import glob, numpy as np, pandas as pd
root = glob.glob("/kaggle/input/**/order.npz", recursive=True)[0].rsplit("/", 1)[0]
order = pd.read_csv(f"{root}/presentation_order.csv")
task3 = np.load(f"{root}/order_answers_task3.npz")
best = task3["mice1_session1_top"][:, 0]      # likeliest character of each test trial
certainty = task3["mice1_session1_p"][:, 0]
```

## Provenance

* **Source.** Everything is computed from the spike recordings, training labels and training pictures of the competition. The order uses only spikes and training labels, never file order, sample numbers
  or timestamps, as the [hosts require](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/772036). The Task 4 response models learn from training trials only and use no order. Since December 29 a stock of parts and a choice per shape are learned from the unlabelled Task 4 recordings, which the hosts' [FAQ of December 28](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/773616) allows.
* **No competition file is included**: no spike trains, no training pictures, no label files. No prediction of another team and no hand-made label either.
* **Method and code.** Explained step by step in the notebook. The code is in `source_code.zip.bin`.
* **Leaderboard.** 110.87374 on December 25, 2026 (all four tasks, at most 150), 91.54087 for the version of December 24 (Tasks 1 to 3, at most 100). The hosts were reviewing recent high scores at that time ([announcement](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/771660)).
* **Validation, Task 3.** In each recording 549 training trials had their label hidden, 4,392 in total. 80.5% were named right, and the submitted characters score 83.3 with the official scorer.
  Our decoders without the order reach 25.4.
* **Validation, Task 4.** 343 training characters kept out of every model, five repeats each: about 38.9 (mouse 1) and 30.2 (mouse 2). Drawings of this kind score about 12 against other characters. Many settings were compared on these characters, so the last few tenths are optimistic.
* **Time covered.** Computed in December 2026. New versions follow when the notebook improves.

## Limits

* Mouse 2 has fewer neurons. Its Task 3 answers are much less certain than those of mouse 1 (64% against 92% named right).
* The certainties are estimates. In the rehearsal, those of mouse 1 were somewhat too low.
* The five orders belong to this experiment only.
* The Task 4 drawings are hedges between the shapes that would explain a response, so strokes look soft or doubled. None of the 600 is exactly a character we know. They are model output, not copied pictures.

## Credits

* **Shipei Xing / Xing Lab** (Kaggle: AlexBingo, `shipeixing`), [SiClink v10 Open Solution](https://www.kaggle.com/datasets/shipeixing/siclink-v10-lb63-03739-open-solution). Copyright 2026 Shipei Xing / Xing Lab,
  code under Apache-2.0. Our NeuroCLIP and CrossMouse decoders and the response model of Task 4 use its networks and training code. We changed the code and trained our own weights. Its predictions are not included.
* **Bowen1314**, [Full disclosure of our 59.31 solution](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/767161): the source of the character table, the two-part rule
  for the extra Task 1 characters, and the exact rendering recipe. Some of our networks were trained with an earlier Task 1 answer of ours that used the 40 characters listed there. The Task 1 answers in this dataset do not use that list.
* **mufasasimon**, [Identify, don't generate](https://www.kaggle.com/code/mufasasimon/siclink-identify-don-t-generate-lb-35-717): the starting point of our encoding-model decoders.
* **Assets.** [Source Han Sans SC 2.005](https://github.com/adobe-fonts/source-han-sans) by Adobe (SIL OFL 1.1; Task 1 characters and practice images of Task 4), [Noto fonts](https://github.com/google/fonts) (SIL OFL 1.1) and [NomNaTong](https://github.com/nomfoundation/font) (MIT) for practice images of Task 4 from other scripts, [Level-1 character table](https://github.com/jaywcjlove/table-of-general-standard-chinese-characters) by jaywcjlove (MIT),
  [cjkvi-ids](https://github.com/cjkvi/cjkvi-ids) character decompositions (CHISE data, GPLv2).
* **SiClink team** for the recordings and the competition.

## Licence

Arrays, tables and drawings: CC BY-NC-SA 4.0. Source code: Apache-2.0. They are derived from the competition data, so the
[competition rules](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/rules) apply as well.
