# SiClink Identify + Self-Train: frozen model outputs (public LB 48.144)

Frozen model outputs and code for the public notebook
[SiClink | Identify + Self-Train | LB 48.144](https://www.kaggle.com/code/moranzavdi/siclink-identify-self-train-lb-48-144),
which rebuilds a **48.14393** public-leaderboard submission for the
[SiClink Mouse Visual Reconstruction BCI Challenge](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge)
on Kaggle CPU in about 6 minutes.

## Context

The competition asks for 64×64 images of the Chinese characters a mouse saw, decoded from visual-cortex spikes.
Our pipeline *identifies* the character instead of generating pixels: it scores every candidate glyph against the
spike response and outputs the best glyph's crisp render. The expensive part (metric networks trained on a Mac GPU)
is frozen here as log-likelihood matrices. The notebook re-runs everything after that on Kaggle: self-training on
the test day, window-shift test-time averaging, decoding and packaging.

## Content

The data is one tar file. Kaggle extracts it, so the files below appear under the dataset's input folder.

| File | Size | Shape / dtype | What it is |
|---|---:|---|---|
| `MANIFEST.json` | 9 KB | JSON | sha256 of every file, the expected output pixel hash per stack, and decode settings (τ = 0.17) |
| `frozen/t2_frozen_mice{1,2}.npz` | 134 / 100 MB | `L_ship`, `L_base` (2748, 2748) float32; `P` (2748, 10·U) / `A` (10·U, 10·U) / `q` (2748, 10·U) float64; `ids` (2748,) str; `idx121` (2748,) int64 | Task 2 (session 5) log-likelihood of every test trial (rows) against every glyph in the 2,748-glyph training bank (columns), from the EXP121 metric nets + LDA view; fitted LDA template, scatter and test-day embedding (U = 134 or 78 units, 10 time bins); EXP121 decoded glyph index |
| `frozen/tta192_mice{1,2}.npz` | 239 / 190 MB | `L_ship_k{k}` (2748, 2748) float32, `q_k{k}`, `rows_k{k}_{i}` / `labels_k{k}_{i}` int64, `p192` (2748,) | The same quantities with the test-day spike window shifted by k ∈ {−2, −1, +1, +2} × 10 ms, the pseudo-label sets chosen on the Mac for each shift, and the final EXP192 decode |
| `frozen/pseudo_mice{1,2}.npz` | 0.1 MB each | `rows{i}`, `labels{i}` int64; `p168` | Pseudo-label (trial, glyph) pairs of EXP168 rounds 1–2 and EXP182 |
| `frozen/utility_ffull.npy` | 30 MB | (2748, 2748) float32 | Expected OCF score of outputting glyph j when the truth is glyph i, used for minimum-Bayes-risk decoding |
| `base/exp121_png.zip.bin` | 12 MB | zip of 30,200 64×64 PNGs | Our EXP121 predictions for all tasks. Tasks 1 and 3 are submitted from it unchanged (renamed `.bin` so Kaggle does not unpack it) |
| `code/` | 57 files, < 1 MB | Python, JSON | Exact import closure of our pipeline scripts and the locked hyper-parameter reports they read |

Nothing here is raw competition data: no spike trains, stimulus images, ground-truth labels or competition files.
The official submission adapter (`convert_to_kaggle.py`) is not included; the notebook reads it from the competition input.

## Coverage

* **Temporal.** The arrays cover the competition's test day (session 5) for Task 2. Each trial is the 250 ms
  response window after stimulus onset, binned at 10 ms; the window-shift arrays move it by up to ±20 ms. There is
  no calendar time dimension.
* **Spatial / geospatial.** Not applicable: laboratory recordings from the visual cortex of 2 mice
  (`mice1` 134 units, `mice2` 78 units). There is no location data.
* **Stimuli.** The 2,748-glyph bank of the competition's training set (64×64 Chinese characters).

## Provenance and collection methodology

1. **Source.** All arrays are computed from the official competition data (Kaggle Data tab) under the competition rules.
2. **Training (Mac, Apple MPS GPU).** EXP121: metric networks and an LDA view trained on sessions 1–4 give the
   Task 2 log-likelihood matrices `L_ship` / `L_base`.
3. **Self-training (session 5, transductive).** EXP168 (Poisson template self-training, 2 rounds) and EXP182
   (LDA-template self-training) pick high-confidence pseudo-labels on the test day. EXP192 repeats this for spike
   windows shifted by −2..+2 bins and averages the final logits.
4. **Freezing.** GPU vs CPU float differences flip a few rows, so the Mac logits and pseudo-label sets are frozen
   here (`scripts/export_kaggle_live_stack.py`). The notebook rebuilds everything else from the competition data
   and asserts that its output is pixel-identical to the Mac package (`MANIFEST.json`, pixel sha256 `2f66d277…4d45`).
5. **Validation.** Leave-one-day-out cross-validation with OCF scored on PNGs; EXP192 vs EXP182: +0.375 OCF on Task 2
   (z = 2.48, every mouse positive) before submission.

Key file hashes (sha256, first 16 hex): `t2_frozen_mice1` ef2370bcd66d1007, `t2_frozen_mice2` 6002d660f82b13c5,
`tta192_mice1` b9a49fae210f554d, `tta192_mice2` 8f3fe8f5b2c2a3ed, `utility_ffull` 92df14853ea5bfca,
`exp121_png.zip.bin` 15eb568fb5e941d7. Full hashes are in `MANIFEST.json`.

## Scores it reproduces

| Stack | What it adds | Public LB |
|---|---|---:|
| `exp121` | Identify pipeline (T1/T3 + T2 metric + LDA fusion) | 47.89296 |
| `exp168` | T2 Poisson self-training | 47.97608 |
| `exp192` (default) | + EXP182 LDA self-training + 5-shift window test-time averaging | **48.14393** |

All 30,200 test rows are on the public leaderboard (no private split).

## How to use

Attach this dataset and the competition data to a notebook, or fork the public notebook. Minimal load:

```python
import glob, numpy as np
# Kaggle unpacks the tar on upload, so the files sit under /kaggle/input/<dataset>/...
path = glob.glob("/kaggle/input/**/t2_frozen_mice1.npz", recursive=True)[0]
z = np.load(path)
L = z["L_ship"]        # (2748 Task 2 trials, 2748 bank glyphs) log-likelihood
top1 = L.argmax(1)     # most likely training-bank glyph per trial
```

## Limitations

* **Test-day specific and transductive.** The arrays were fitted for this competition's session-5 test trials;
  they do not transfer to other recordings, mice or stimuli.
* **Identification only.** Outputs are glyphs from the training bank (Tasks 2 and 3) or the 340-candidate set (Task 1);
  a character outside those sets cannot be produced.
* **Frozen stages.** The GPU-trained networks themselves are not included; only their outputs.

## License

* **Code** (`code/`): Apache-2.0, as competition rule C.6.b requires for code used to generate a submission
  ("an Open Source Initiative license … that in no event limits commercial use").
* **Arrays and predictions** (`frozen/`, `base/`): CC BY-NC-SA 4.0. They are derived from Competition Data, which rule
  B.4.a limits to non-commercial use, competition participation and academic research.
* Use with the competition data is subject to the
  [competition rules](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/rules);
  rule B.4.b forbids redistributing the Competition Data itself, so none is included.

## Acknowledgements

* The identification approach and the 340 Task-1 candidate glyphs (`code/siclink/exp28_krr_assign/data/CAND_BITS.b64`)
  come from the public notebook
  [SiClink | Identify, don't generate | LB 35.717](https://www.kaggle.com/code/mufasasimon/siclink-identify-don-t-generate-lb-35-717)
  by **mufasasimon**. Thank you.
* Candidate glyphs are rendered from Noto Sans CJK SC Regular (SIL Open Font License 1.1).
* Competition data, OCF metric and submission adapter: SiClink (competition host).

## Changelog

* v1 (2026-12-10): EXP121 / EXP168 / EXP182 / EXP192 frozen outputs; reproduces public LB 48.14393.
