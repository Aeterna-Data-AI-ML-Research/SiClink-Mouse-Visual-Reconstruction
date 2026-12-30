# Official evaluation & submission canon

**Source of truth for agents.** Mirror of the competition Evaluation / Submission text.
Update this file when the host page changes; keep `AGENTS.md` and `.cursor/rules/` in sync.

**Submit policy:** `ALLOW_KAGGLE_SUBMIT = False` until the user explicitly unlocks. Ask before any Kaggle upload.

## Update of 2026-12-25: Task 4, up to 150 points (read on the host page at 10:30 Israel time)

- **Score:** \(S_{\mathrm{final}} = (S_1+S_2+S_3)/3 + 0.5\,S_4\). Tasks 1-3 are unchanged (up to 100); Task 4 adds up to 50.
- **Task 4, Novel Glyph Reconstruction:** 600 samples (300 per mouse, different glyphs for each mouse), 20 repeats each, new `session6` with its own spike sorting
  (mice1 125 units, mice2 68) and its own presentation order per mouse. Training: all 5 repeats of the 2,748 known characters in session 6 (`train/<mouse>/session6.npz`).
  The glyphs are not in a character dictionary ("without assuming membership in any standard Chinese character dictionary").
- **IDs:** `test_task4_pic0-299` = mice1, `test_task4_pic300-599` = mice2. The loader returns mice2 first: match by `sample_id`, never by row.
- **Submission:** one file with **30,800** rows for all four tasks. Old 30,200-row submissions keep their score with 0 for Task 4; scores of different submissions are not added.
  The new converter has `--merge-prev PREV.zip --task4 DIR OUT.zip` and `--check`.
- **Confirmed as allowed for Tasks 1-3** (forum 771660, 770969, 772036): order reconstruction from the released recordings, training labels and training images;
  training or adapting on unlabelled test recordings, including with the own model's predictions. No row order, sample ids, seeds, hand labels. The statement names Tasks 1-3 only, so ask before using the order for Task 4.
- Everything must be reproducible; no private holdout; best public score counts.
- **Early window ends (forum 770969, hosts' replies of 2026-12-28 and 2026-12-29, read 2026-12-29 at 15:07 Israel time):** trials whose recording window ends slightly early may be used to help reconstruct the presentation order, "provided the feature is derived solely from the released spike times and the process is fully reproducible". After a participant added that the short windows come in pairs at a fairly regular spacing and that they would use this too, the hosts wrote: "Our previous answer remains unchanged."
- **Hosts' Task 4 FAQ of 2026-12-28 (forum thread 773616, read at 14:05 Israel time), all five answers:**
  1. Public character lists, openly licensed fonts and computer-generated shapes may be used as training or candidate images, within the external data rules and licences; document resources and generation methods.
  2. **The unlabelled Task 4 test recordings may be used for model training, fine-tuning, parameter estimation or calibration**, including through the own model's predictions or the known grouping of repeated trials within each sample.
  3. Models trained or adapted with the unlabelled test recordings of Tasks 1-3 may also be used for Task 4.
  4. The presentation order of session 6 may be reconstructed from the released spike recordings alone and used to assist decoding; the whole reconstruction must be reproducible.
  5. The hosts will not say more about origin, font or size of the Task 4 glyphs.
  Unchanged: no row order, sample ids, seeds, hand labels (thread 772036).
  **Hosts' reply under the FAQ, 2026-12-28 afternoon (relayed by the user):** "File row order, sample IDs, other metadata and shuffle seed guessing are not permitted for presentation order reconstruction across all four tasks. However, released training labels and images may also be used alongside neural recordings." Q4 of the FAQ was updated to say so.
- **Hosts' FAQ rewritten on 2026-12-30 (same thread 773616, now "[Official] Task 1-4 FAQ | Rules, Evaluation & General Requirements"; read 2026-12-30, 19:40 Israel time). It now covers all four tasks:**
  - 1.1 Presentation order: spikes, training labels and training images may be used; "Row order, sample IDs, metadata and shuffle-seed guesses are not permitted. This applies to all four tasks." (Session 6 included, hosts' reply under the FAQ.)
  - 1.2 Unlabelled test inputs may be used for training, fine-tuning, parameter estimation and calibration (own predictions, known grouping of repeats); no hidden labels, no manual labelling, no human predictions; fully reproducible. All four tasks.
  - 1.3 External character lists and public fonts allowed for training and candidate images, no limit on list, font or set size; document resources and generation methods.
  - 1.4 Tasks 2 and 3: identifying the character and returning its picture from `train/pictures.npz` is acceptable. Not applicable to Tasks 1 and 4.
  - 1.5 Other teams' published predictions do not meet the reproducibility standard unless the underlying model and solution can be reproduced (repeated by the hosts in thread 774118 on Dec 30 about our public prediction dataset).
  - 2.1 Ranking by best valid public leaderboard score before the deadline; method / speed not scored; no private evaluation.
  - 3.1 No details on origin, font or size of the Task 4 glyphs. 3.2 A model trained or adapted on unlabelled test recordings of Tasks 1-3 may be used for Task 4 (document which recordings and how).
  - 4 For all tasks: every external resource with source and licence; the full process reproducible including candidate generation, transfer across tasks and order reconstruction; "Permission to use a method does not guarantee prize eligibility."
  - Thread 770969, hosts on Dec 30: adaptation and order reconstruction "Both approaches are permitted, and the submission will be evaluated in the same way" (refer to 1.1 and 1.2).

The text below describes Tasks 1-3 as before the update.

## How scoring works (OCF)

Each reconstructed **64×64** single-channel grayscale PNG (`<sample_id>.png`, white character on black) is paired with its hidden ground-truth character and scored with **OCF (Oriented Contour Fidelity)** on a **0–100** scale (higher is better).

1. **Preprocessing:** Submitted PNG (`uint8`, 0–255) → normalize to `[0, 1]` by `/255`. Ground truth → binarize at threshold **128** (1 = stroke, 0 = background).
2. **Small-shift & deformation alignment:** Align reference to prediction with minor rigid moves (**rotations ±10°**, **translations ±2 px**) plus smooth local displacement (**up to 2 px**). Judges structural legibility, not sub-pixel registration.
3. **Multi-scale directional contours:** Scales **σ ∈ {1, 2, 4}** px; orientations **0°, 45°, 90°, 135°**. Compare directional contour energy; overlap energy \(h_\sigma(x)\) between prediction \(a_\sigma(x)\) and aligned reference \(b_\sigma(x)\).
4. **Per-image score:** Ratio of total overlapping contour energy to total union contour energy across scales and pixels (0–100). Exact match to binarized ref → **100**; blank prediction vs a character → **0**.

Official local implementations (do **not** fork behavior):

- CPU: `sources/participant_package_en/src/ocf/ocf_native.py`
- GPU: `sources/participant_package_en/src/ocf/ocf_cuda.py`
- API: `from src.ocf.score import score, score_png`

Local validation **must** pass predictions through the same uint8 PNG path before calling `score` (see `siclink.metrics.eval_ocf_uint8`).

## Task & final aggregation

| Task \(j\) | \(N_j\) | Task score |
|---|---:|---|
| 1 | **2,720** | \(S_1 = \frac{1}{N_1}\sum_i s_{1,i}\) |
| 2 | **5,496** | \(S_2 = \frac{1}{N_2}\sum_i s_{2,i}\) |
| 3 | **21,984** | \(S_3 = \frac{1}{N_3}\sum_i s_{3,i}\) |

\[
S_{\mathrm{final}} = \frac{S_1 + S_2 + S_3}{3}
\]

Equal task weights — **not** sample-count weighted. Task3 has ~8× more images than Task1 but only 1/3 of the final score.

All **30,200** samples are on the **public** leaderboard; **no private holdout**. Prize eligibility still subject to rules review/verification.

## Submission format

### A — PNG archive `submission.zip` (participant package)

Root layout (no extra parent folder):

```text
submission.zip
├── task1/                  # 2,720 grayscale PNGs (64×64)
│   ├── test_task1_pic0.png
│   ├── ...
│   └── test_task1_pic2719.png
├── task2/                  # 5,496 grayscale PNGs (64×64)
│   ├── test_task2_pic0.png
│   ├── ...
│   └── test_task2_pic5495.png
└── task3/                  # 21,984 grayscale PNGs (64×64)
    ├── test_task3_pic0.png
    ├── ...
    └── test_task3_pic21983.png
```

Each file: **64×64**, mode **`L`**, 8-bit grayscale, white-on-black. Prefer official `src.submission`.

### B — Kaggle upload `kaggle_submission.zip`

```bash
python -m pip install Pillow
python convert_to_kaggle.py submission.zip kaggle_submission.zip
```

Adapter path in this repo: `sources/kaggle_submission_adapter/convert_to_kaggle.py`.

Upload **`kaggle_submission.zip` only** (not the PNG zip). It contains `submission.csv` with **30,200** rows and exactly two columns:

| Column | Content |
|---|---|
| `sample_id` | Exact test ID, e.g. `test_task1_pic0` |
| `prediction` | Standard base64 of the 64×64 8-bit grayscale PNG |

Converter validates IDs/formats and **preserves every pixel**. `sample_submission.csv` is a black-image placeholder, not a model baseline.

## Agent checklist (update as we harden)

| Requirement | Repo status | Where |
|---|---|---|
| Pred `/255`, ref `>=128` | Implemented | `siclink/metrics.py`, notebooks |
| Official OCF only | Implemented | vendor `src.ocf.*` untouched |
| Equal-mean `(S1+S2+S3)/3` | Implemented | `siclink.metrics.equal_mean` |
| Nj matches catalog | Verified official | `reports/dataset_verification.json` |
| PNG zip layout | Documented; full dry-run pending | `docs/submission.md` |
| Adapter → CSV zip | Documented; full dry-run pending | adapter README |
| Upload blocked | Hard assert | `ALLOW_KAGGLE_SUBMIT=False` |
| Balance Task1/2/3 | Protocol + gates | `siclink/validation.py`, `reports/lb_compare_and_gates.md` |
