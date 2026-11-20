# Submission pipeline

## Limits

- **1 submission / team / day (UTC)**
- Select **1** final submission for prize ranking
- Ranking = best valid **public** LB score before deadline (no private test)

## Step A — PNG archive

Produce `submission.zip` with **exactly** this layout at the zip root:

```text
task1/<sample_id>.png   # 2,720 files
task2/<sample_id>.png   # 5,496 files
task3/<sample_id>.png   # 21,984 files
```

Each file: **64×64**, 8-bit, mode **`L`**, white character on black.

Prefer the official packager:

```bash
# from sources/participant_package_en after predict
# example/predict.py calls src/submission.py and writes submission.zip
python -m example.predict \
  --data ../../data/official_dataset \
  --checkpoints ../../runs/<name> \
  --output ../../submissions/<name>
```

## Step B — Kaggle container

```bash
python sources/kaggle_submission_adapter/convert_to_kaggle.py \
  submissions/<name>/submission.zip \
  submissions/<name>/kaggle_submission.zip
```

Upload **`kaggle_submission.zip` only**. It contains `submission.csv` with columns:

```text
sample_id,prediction
```

`prediction` = base64-encoded PNG bytes. The adapter validates IDs/formats and must not change pixels.

`sample_submission.csv` is a **black-image placeholder**, not a model baseline.

## Checklist before upload

- [ ] 30,200 PNGs, correct task folders, no extra root directory
- [ ] All IDs match catalog / sample submission
- [ ] Local OCF sanity on a validation split
- [ ] Team has remaining daily quota
- [ ] Run notes saved under `submissions/<name>/` or `runs/<name>/`

## Do not

- Upload the PNG zip directly to Kaggle
- Hand-edit `submission.csv` pixels
- Submit from multiple Kaggle accounts
