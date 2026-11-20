# Submissions

Workflow:

1. Train / predict → PNG archive `submission.zip` with root folders `task1/`, `task2/`, `task3/`
   (30,200 grayscale 64×64 PNGs named `<sample_id>.png`). Use
   `sources/participant_package_en/src/submission.py` or `example/predict.py`.
2. Convert for Kaggle upload:

```bash
python sources/kaggle_submission_adapter/convert_to_kaggle.py \
  submissions/submission.zip \
  submissions/kaggle_submission.zip
```

3. Upload **`kaggle_submission.zip`** (contains `submission.csv`), not the PNG zip.

Limits (rules): **1 submission / team / day (UTC)**; select **1 final** submission; max team size **5**.
