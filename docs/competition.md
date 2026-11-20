# Competition overview

**Title:** SiClink Mouse Visual Reconstruction BCI Competition  
**Host:** Global SiClink  
**Page:** https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge

Canonical Evaluation / Submission text for agents: **[evaluation.md](evaluation.md)**.

## Goal

From visual-cortex spike activity recorded while a mouse views a stimulus, reconstruct the **64×64** single-channel grayscale Chinese character (white strokes on black) that was shown for **250 ms**.

## Why it is hard

Characters share radicals and differ by fine stroke structure. Coarse texture that can hide errors in natural-scene decoding does not help here. The metric (OCF) scores **oriented contour fidelity**, not raw MSE.

## Three tasks (equal weight 1/3 each)

| Task | What generalizes | Trials available | Test samples \(N_j\) |
|---|---|---:|---:|
| **1** | Unseen characters, same sessions (s1–4) | 20 / sample | **2,720** |
| **2** | Seen characters, **cross-day** session5 | 4 / sample | **5,496** |
| **3** | Seen characters, **single** held-out trial (s1–4) | 1 / sample | **21,984** |

Submit **exactly one image per `sample_id`**. For tasks 1–2 you may average/select/combine trials inside the sample.

## Scoring (host Evaluation summary)

1. Prediction PNG (`uint8`) → float `/255` in `[0,1]`
2. Reference → binary at threshold **128**
3. Align reference: rotation **±10°**, translation **±2 px**, smooth displacement ≤2 px
4. Multi-scale directional contours: **σ ∈ {1, 2, 4}**, orientations **0° / 45° / 90° / 135°**
5. Per-image OCF = overlap / union contour energy → **0–100** (exact match 100; blank vs character 0)
6. Task score \(S_j =\) mean over that task’s \(N_j\) images
7. **Final = \((S_1 + S_2 + S_3) / 3\)** — equal task weights, **not** N-weighted

All **30,200** test samples are on the **public** leaderboard (**no private holdout**). Prize awards still require rules compliance and sponsor verification.

Official implementations: `sources/participant_package_en/src/ocf/` (`ocf_native.py`, `ocf_cuda.py`, `score.py`). Do not fork metric behavior.

## Submission (host summary)

1. Build `submission.zip` with root folders `task1/`, `task2/`, `task3/` and one **64×64** mode-`L` PNG per ID.
2. Convert with `convert_to_kaggle.py` → **`kaggle_submission.zip`** (`submission.csv`: `sample_id`, base64 `prediction`).
3. Upload **only** `kaggle_submission.zip`. Details: [submission.md](submission.md), [evaluation.md](evaluation.md).

**Repo policy:** `ALLOW_KAGGLE_SUBMIT = False` until the user unlocks.

## Prizes & timeline

- Pool: **USD 10,000** gross (1st $4k … 6th–10th $200 each)
- Final submission deadline: **2027-01-20 10:00 UTC**
- Does not award Kaggle medals/points

## Citation

SiClink. SiClink Mouse Visual Reconstruction BCI Competition.  
https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge, 2026. Kaggle.
