# Kaggle Submission Adapter

This adapter changes only the submission container. It does not resize, threshold,
normalize, or otherwise change prediction pixels. The image protocol and OCF
evaluation remain unchanged.

## Prepare Images

Use the participant package to generate `submission.zip` with exactly these paths:

```text
task1/test_task1_pic0.png ... test_task1_pic2719.png
task2/test_task2_pic0.png ... test_task2_pic5495.png
task3/test_task3_pic0.png ... test_task3_pic21983.png
```

Each prediction must be one 64x64, 8-bit, single-channel grayscale PNG (mode L).
Do not include extra files or another outer directory in the ZIP.

## Convert for Kaggle

```bash
python -m pip install Pillow
python convert_to_kaggle.py submission.zip kaggle_submission.zip
```

Upload **kaggle_submission.zip** to Kaggle. This archive contains one
`submission.csv` with exactly two columns: `sample_id,prediction`.
The prediction field is the standard base64 encoding of the grayscale PNG file.
The converter validates all 30,200 IDs and image formats and removes metadata
without changing pixels. The original PNG ZIP is not a Kaggle submission file.

`sample_submission.csv` contains all valid IDs and placeholder black images. It
illustrates the transport format, not a baseline model. No test answers are included.

## Evaluation

The host decodes the PNG values to grayscale intensities in [0, 1]. Ground-truth
images are binarized at 128 following the supplied official OCF implementation.
The final score is the equal mean of the three task-level mean OCF scores (0-100,
higher is better), not a sample-count-weighted mean. All samples contribute to the
public leaderboard. Scores remain subject to the verification requirements in
the Competition Rules.
