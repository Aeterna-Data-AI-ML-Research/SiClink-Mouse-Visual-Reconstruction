# SiClink Mouse Visual Reconstruction BCI Challenge

Local working repo for the Kaggle competition
[SiClink Mouse Visual Reconstruction BCI Competition](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge).

**Goal:** reconstruct **64×64** grayscale Chinese-character images (white on black) from mouse visual-cortex spike activity recorded over a **250 ms** stimulus window.

**Deadline:** 20 Jan 2027, 10:00 UTC · **Prize pool:** USD 10,000 · **Metric:** equal mean of three task OCF scores (0–100).

## Repository layout

```text
.
├── configs/paths.yaml          # canonical paths
├── data/
│   ├── raw/                    # Kaggle zip + file manifest
│   ├── demo_dataset/           # tiny bundled subset (smoke tests)
│   └── official_dataset/       # full train/test (gitignored binaries)
├── notebooks/
│   └── 01_eda_baseline.ipynb   # first EDA + trivial baseline sketch
├── reports/
│   └── ds_audit_report.md      # DS audit / onboarding report
├── sources/
│   ├── participant_package_en/ # official loader, OCF, DDPM example
│   ├── participant_package_zh/ # Chinese guide (same code)
│   └── kaggle_submission_adapter/
├── models/  runs/  submissions/
└── requirements.txt
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Smoke-test on demo data (official paths)
cd sources/participant_package_en
python -m example.train --data ../../data/demo_dataset --output ../../runs/demo --epochs 1
python -m example.predict --data ../../data/demo_dataset --checkpoints ../../runs/demo --output ../../submissions/demo
```

For the full dataset, point `--data` at `../../data/official_dataset` (must contain `catalog.json`).

## Data summary

| Split | Path | Samples | Trials / sample |
|---|---|---:|---:|
| Train | `data/official_dataset/train/` | 87,936 | 1 |
| Task 1 (unseen chars, same sessions) | `test/task1/` | 2,720 | 20 |
| Task 2 (seen chars, cross-day `session5`) | `test/task2/` | 5,496 | 4 |
| Task 3 (seen chars, held-out single trial) | `test/task3/` | 21,984 | 1 |

Mice: `mice1` (134 units), `mice2` (78 units). Sessions 1–4 train / task1 / task3; session 5 = task2 only.

## Submission

1. Build PNG zip (`task1/`, `task2/`, `task3/` at root) via `src/submission.py`.
2. Convert: `python sources/kaggle_submission_adapter/convert_to_kaggle.py submission.zip kaggle_submission.zip`
3. Upload **`kaggle_submission.zip`** (CSV of base64 PNGs). Limits: **1/day/team**.

## Docs

| Doc | Audience |
|---|---|
| [`AGENTS.md`](AGENTS.md) | **Agents** — mandatory project instructions |
| [`docs/`](docs/README.md) | Competition, data, modeling, submission, compliance |
| [`reports/ds_audit_report.md`](reports/ds_audit_report.md) | Full DS onboarding audit |
| [`sources/participant_package_en/README.md`](sources/participant_package_en/README.md) | Official package walkthrough |
| [`sources/participant_package_en/SCORING.md`](sources/participant_package_en/SCORING.md) | OCF metric detail |
| [`.cursor/rules/`](.cursor/rules/) | Cursor rules (always-on + scoped) |

## License / data use

Competition data: **competition use + non-commercial & academic research** only (see Rules). Do not redistribute publicly. See [`docs/compliance.md`](docs/compliance.md).
