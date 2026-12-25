# SiClink: the recovered presentation order (public LB 91.54)

Precomputed inputs of the notebook [SiClink | Presentation Order | LB 91.54](https://www.kaggle.com/code/moranzavdi/siclink-presentation-order-lb-91-54), which rebuilds our December 24 submission (public LB **91.54**) for the
[SiClink Mouse Visual Reconstruction BCI Challenge](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge) on a Kaggle CPU in about six minutes.

## Context

Two mice looked at Chinese characters while neurons in their visual cortex were recorded. The task is to draw the character of each test trial from 250 ms of brain activity.

The characters were shown in one fixed order, the same in every recording. The released trials are shuffled, but the start of a trial still carries the end of the trial before it.
Matching ends to beginnings over ten recordings recovers the order. A test trial can then be named by *where it fits*, not only by what its own activity looks like.
The steps that need hours (networks, order, decoding) ran on a Mac. Their results are stored here.

## Content

Characters are numbered 0 to 2,747 as in the competition's `train/pictures.npz`. Recordings go mouse 1 sessions 1 to 4, then mouse 2 sessions 1 to 4.

| File | What it is |
|---|---|
| `presentation_order.csv` | The recovered order as a table: five passes of 2,748 characters |
| `rehearsal.csv` | Test of the method on hidden training trials, one row per recording |
| `order.npz` | The same order for the notebook. `next_character` int16 [5, 2748] and its `certainty` float16; `pass_of_trial` int8 [8, 2748, 4] and `pass_certainty` float16: in which pass each training trial was shown |
| `answers_task1.npz` | The 340 unseen characters: `images` uint8 [340, 64, 64], `chars`, and per recording `*_ids`, `*_p` float16 [340, 340] (probability of each character for each group of 20 trials), `*_choice` int16 |
| `order_answers_task2.npz` | Per mouse: `*_ids`, `*_top` int16 [2748, 64] (the 64 likeliest characters), `*_p` float16 (their probabilities) |
| `order_answers_task3.npz` | The same for each of the 8 recordings, one row per test trial |
| `generator.pt` | PyTorch weights of the small U-Net (295k parameters) that draws uncertain answers |
| `similarity.npy` | float16 [2748, 2748]: expected OCF score (0 to 100) of drawing character *row* when the truth is character *column* |
| `rehearsal.json` | The rehearsal numbers as the notebook reads them |
| `reference.npz` | A check of the notebook's output, without pictures: `character` int16 [30200], the number of the plain character shown for each test sample (Task 1: 0 to 339, Tasks 2 and 3: 0 to 2747), or -1 for a drawn image; `blocks` uint8 [n, 8, 8], the mean gray level of 8 by 8 blocks of each drawn image |
| `source_code.zip.bin` | Python source of every step behind these files, with a guide (`HOW_TO_RUN.md`) and the Apache-2.0 notice for the parts taken from v10. A normal zip file: remove `.bin` and unpack it (the ending keeps Kaggle from splitting it into about 500 files) |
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
| `ocf` | Mean official OCF score of the drawn images, 0 to 100 |
| `ocf_picture_only` | Approximate mean OCF of our decoders without the order |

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
  or timestamps, as the [hosts require](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/772036).
* **No competition file is included**: no spike trains, no training pictures, no label files. No prediction of another team and no hand-made label either.
* **Method and code.** Explained step by step in the notebook. The code is in `source_code.zip.bin`.
* **Leaderboard.** 91.54087 on December 24, 2026. The hosts were reviewing recent high scores at that time ([announcement](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/771660)).
* **Validation.** In each recording 549 training trials had their label hidden, 4,392 in total. With the order 67.7% were named right, and the drawn images scored 72.6 with the official scorer.
  Our decoders without the order reach 25.4.
* **Time covered.** Computed in December 2026. The data are final and will not be updated on a schedule.

## Limits

* Mouse 2 has fewer neurons. Its Task 3 answers are much less certain than those of mouse 1 (49% against 87% named right).
* The certainties are estimates. In the rehearsal, those of mouse 1 were somewhat too low.
* The five orders belong to this experiment only.

## Credits

* **Shipei Xing / Xing Lab** (Kaggle: AlexBingo, `shipeixing`), [SiClink v10 Open Solution](https://www.kaggle.com/datasets/shipeixing/siclink-v10-lb63-03739-open-solution). Copyright 2026 Shipei Xing / Xing Lab,
  code under Apache-2.0. Our NeuroCLIP and CrossMouse decoders use its networks and training code. We changed the code and trained our own weights. Its predictions are not included.
* **Bowen1314**, [Full disclosure of our 59.31 solution](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/767161): the source of the character table, the two-part rule
  for the extra Task 1 characters, and the exact rendering recipe. Some of our networks were trained with an earlier Task 1 answer of ours that used the 40 characters listed there. The Task 1 answers in this dataset do not use that list.
* **mufasasimon**, [Identify, don't generate](https://www.kaggle.com/code/mufasasimon/siclink-identify-don-t-generate-lb-35-717): the starting point of our encoding-model decoders.
* **Assets.** [Source Han Sans SC 2.005](https://github.com/adobe-fonts/source-han-sans) by Adobe (SIL OFL 1.1), [Level-1 character table](https://github.com/jaywcjlove/table-of-general-standard-chinese-characters) by jaywcjlove (MIT),
  [cjkvi-ids](https://github.com/cjkvi/cjkvi-ids) character decompositions (CHISE data, GPLv2).
* **SiClink team** for the recordings and the competition.

## Licence

Arrays, tables and weights: CC BY-NC-SA 4.0. Source code: Apache-2.0. They are derived from the competition data, so the
[competition rules](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/rules) apply as well.
