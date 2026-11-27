# SiClink exp05 inductive submission package

**Public leaderboard: 22.63617** · submission ref `58677524` · SHA256 `2f703a21266d34d2…e27b`

Predictions-only artifact for the [SiClink Mouse Visual Reconstruction BCI Challenge](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge). Equal access for all participants via this **public** Kaggle dataset.

## Files

| File | Description |
|---|---|
| `kaggle_submission.zip` | Adapter CSV zip (`sample_id`, `prediction`) — **upload this** |
| `QUICKSTART.md` | Fastest path to verify + submit |
| `verify_sha.py` | Checks SHA256 matches the scored run |
| `cover.png` | Dataset banner |
| `dataset-metadata.json` | Kaggle metadata (API uploads) |

## Integrity (do this first)

```bash
python verify_sha.py
# expect: OK 2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b
```

| Check | Expected |
|---|---|
| SHA256 | `2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b` |
| Rows | 30,200 |
| Task counts | T1=2720 · T2=5496 · T3=21984 |
| Track | Inductive (no Sinkhorn / test-block remap) |

If you re-zip, re-encode PNGs, or open/save in Excel, the score may change even if the notebook “looks” the same.

## How to submit

1. Download `kaggle_submission.zip` from this dataset.
2. Open the competition **Submit Predictions** page.
3. Upload **this zip unchanged**.
4. Respect **1 submission / team / day (UTC)**.

Notebook path (optional): attach this dataset → copy zip to `/kaggle/working/` → download from output → submit.

Companion: [OCF Audit / 14-point verifier](https://www.kaggle.com/code/moranzavdi/siclink-ocf-audit-v1-drift-14-point-verifier).

## What you get vs what you don’t

**Included:** the exact scored prediction archive for public LB **22.63617**.  
**Not included:** competition spike NPZs, glyph `pictures.npz`, or training weights. Get data from the competition Data tab after accepting the rules.

## Modeling notes (high level)

- Host metric: official **OCF** after PNG `/255` float preds and GT binarize at **128**.
- Aggregation: \((S_1+S_2+S_3)/3\) — Task3 volume ≠ Task3 weight.
- This zip: inductive multi-view residual / closed-set MBR family (exp05 Pareto floor).
- Transductive fuses from the same account scored **worse** on public LB; treat TD uniqueness lifts with caution.

## Rules & license

- Packaging/docs layer: **CC-BY-4.0** (see dataset license).
- Competition data & participation: follow live [SiClink rules](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/rules) (non-commercial / academic; no private sharing of competition data outside eligible teams).
- This dataset is public so every eligible participant can access the same file.

## FAQ

**Will every re-upload score 22.63617?**  
Only if the bytes match the SHA above.

**Can I use this in a team merge?**  
Follow Kaggle team / submission rules; still one submit per team per day.

**Is this the final private LB?**  
No — only a public-LB reference package.

**How do I beat it?**  
Train your own inductive closed-set / Exact-OCF MBR stack with full-fold CV; don’t chase Task3-only or unverified TD remaps.

## Acknowledgments

SiClink organizers; official `participant_package_en` and `kaggle_submission_adapter`.

## Context

SiClink asks for 64×64 reconstructions from mouse visual-cortex spikes. The host scores **Oriented Contour Fidelity (OCF)** and averages Task1/2/3 equally. Packaging mistakes (wrong archive type, anti-aliased self-scores, Task3-only optimization) waste the daily submit.

## Inspiration

Use this zip as a **calibration anchor**:

1. Confirm your local verifier and Kaggle upload path can reproduce **22.63617**.
2. Then replace it with your own inductive model while keeping PNG parity and equal-mean reporting.
3. Share improvements publicly (notebook / dataset) so all participants benefit equally.
