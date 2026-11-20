# Competition overview

**Title:** SiClink Mouse Visual Reconstruction BCI Competition  
**Host:** Global SiClink  
**Page:** https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge

## Goal

From visual-cortex spike activity recorded while a mouse views a stimulus, reconstruct the **64×64** single-channel grayscale Chinese character (white strokes on black) that was shown for **250 ms**.

## Why it is hard

Characters share radicals and differ by fine stroke structure. Coarse texture that can hide errors in natural-scene decoding does not help here. The metric (OCF) scores **oriented contour fidelity**, not raw MSE.

## Three tasks (equal weight 1/3 each)

| Task | What generalizes | Trials available | Test samples |
|---|---|---:|---:|
| **1** | Unseen characters, same sessions (s1–4) | 20 / sample | 2,720 |
| **2** | Seen characters, **cross-day** session5 | 4 / sample | 5,496 |
| **3** | Seen characters, **single** held-out trial (s1–4) | 1 / sample | 21,984 |

Submit **exactly one image per `sample_id`**. For tasks 1–2 you may average/select/combine trials inside the sample.

## Scoring

1. Prediction PNG → float `/255` in `[0,1]`
2. Reference → binary at threshold **128**
3. Constrained alignment (rot ±10°, trans ±2 px + limited warp)
4. Multi-scale oriented contour overlap → OCF in **0–100**
5. Task score = mean over that task’s images  
6. **Final = (S1 + S2 + S3) / 3**

All **30,200** test samples are on the **public** leaderboard (no private holdout). Prize awards still require rules compliance and sponsor verification.

Official implementations: `sources/participant_package_en/src/ocf/`.

## Prizes & timeline

- Pool: **USD 10,000** gross (1st $4k … 6th–10th $200 each)
- Final submission deadline: **2027-01-20 10:00 UTC**
- Does not award Kaggle medals/points

## Citation

SiClink. SiClink Mouse Visual Reconstruction BCI Competition.  
https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge, 2026. Kaggle.
