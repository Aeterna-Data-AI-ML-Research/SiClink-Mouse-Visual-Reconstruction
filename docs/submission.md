# Submission pipeline

Canonical host text: **[evaluation.md](evaluation.md)**.  
**Do not upload** while `ALLOW_KAGGLE_SUBMIT = False`. Ask the user before any Kaggle submit.

## Limits

- **1 submission / team / day (UTC)**
- Ranking = best valid **public** LB score before deadline (**no private test**; all 30,200 samples score)
- Prize eligibility subject to rules review/verification

## Step A — PNG archive `submission.zip`

Produce **exactly** this layout at the zip root (no extra parent directory):

```text
submission.zip
├── task1/                  # 2,720 PNGs
│   ├── test_task1_pic0.png
│   ├── ...
│   └── test_task1_pic2719.png
├── task2/                  # 5,496 PNGs
│   ├── test_task2_pic0.png
│   ├── ...
│   └── test_task2_pic5495.png
└── task3/                  # 21,984 PNGs
    ├── test_task3_pic0.png
    ├── ...
    └── test_task3_pic21983.png
```

Each file: **64×64**, 8-bit, mode **`L`**, white character on black.

Prefer the official packager (`sources/participant_package_en/src/submission.py` / `example/predict.py`).

## Step B — Kaggle container

```bash
python -m pip install Pillow
python sources/kaggle_submission_adapter/convert_to_kaggle.py \
  submissions/<name>/submission.zip \
  submissions/<name>/kaggle_submission.zip
```

Upload **`kaggle_submission.zip` only**. Contents: `submission.csv` with **30,200** rows and columns:

| Column | Content |
|---|---|
| `sample_id` | Exact ID, e.g. `test_task1_pic0` |
| `prediction` | Standard base64 of the 64×64 8-bit grayscale PNG |

The converter validates IDs/formats and **preserves every pixel**. Only the container changes; OCF and equal task weights are unchanged.

`sample_submission.csv` is a **black-image placeholder**, not a model baseline.

## Scoring reminder (what the host does after upload)

1. Decode PNG → `/255` float  
2. Binarize hidden GT at **128**  
3. Align + multi-scale OCF (`σ∈{1,2,4}`, 4 orientations)  
4. \(S_j=\mathrm{mean}\) per task; final \((S_1+S_2+S_3)/3\)

Local validation must mirror this via `src.ocf.score` / `siclink.metrics.eval_ocf_uint8`.

## Checklist before upload (when unlocked)

- [ ] **Gate 15 (mandatory):** `PYTHONPATH=. python scripts/verify_gate15_anchor.py --dir submissions/<name>` vs live LB anchor `submissions/exp05_inductive` (`SHA256` starts with `2f703a21`). Hard-fail if `task3/*` not 100% identical / OCF 100, or `task1/*` mean_OCF < 35, or `task2/*` mean_OCF < 40.
- [ ] **Gate 16 (mandatory):** unique glyphs ≥ 450 and max single-glyph freq < 2.5% on each ~2748 closed-set block (covered by `verify_gate15_anchor.py`).
- [ ] Full wrapper: `PYTHONPATH=. python scripts/verify_submission.py --dir submissions/<name>` (14/14 + Gate 15/16)
- [ ] **Never** copy fallback/S3 slots from `exp09_s3_hybrid` — only bit-exact from `exp05_inductive`
- [ ] Gates in `reports/lb_compare_and_gates.md` green (CI + dry-run + Fold-0 quality)
- [ ] 30,200 PNGs, correct task folders, no extra root directory
- [ ] All IDs match catalog / sample submission
- [ ] Local OCF on equal-mean Task1/2/3 proxies (not Task3-only)
- [ ] Team has remaining daily quota
- [ ] Run notes under `submissions/<name>/` or `runs/<name>/`
- [ ] User explicitly set submit unlock for this run

## Do not

- Upload the PNG zip directly to Kaggle
- Hand-edit `submission.csv` pixels
- Submit from multiple Kaggle accounts
- Optimize only Task3 because \(N_3\) is largest
