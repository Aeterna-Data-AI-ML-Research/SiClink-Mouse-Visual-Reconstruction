# Agent instructions — SiClink BCI Challenge

Read this before changing code, data paths, notebooks, or submissions.
Longer references live under `docs/`. Cursor rules in `.cursor/rules/` reinforce the same constraints.

## What this repo is

Kaggle competition: reconstruct **64×64** grayscale Chinese-character images from mouse visual-cortex spikes.

- URL: https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge
- Metric: **OCF** (0–100); final score = equal mean of Task1/2/3 means (not sample-count weighted)
- Deadline: **2027-01-20 10:00 UTC**
- Submission limit: **1 per team per day (UTC)**; max team size **5**

## Canonical paths (`configs/paths.yaml`)

| Role | Path |
|---|---|
| Full dataset (has `catalog.json`) | `data/official_dataset/` |
| Tiny smoke-test data | `data/demo_dataset/` |
| Official loader / OCF / DDPM example | `sources/participant_package_en/` |
| Kaggle CSV adapter | `sources/kaggle_submission_adapter/` |
| Experiments | `runs/`, `models/` |
| Submission artifacts | `submissions/` |
| Human/agent docs | `docs/`, `reports/ds_audit_report.md` |

Prefer these paths. Do not invent alternate dataset roots.

## Hard rules for agents

1. **Do not redistribute competition data** (NPZs, images, predictions) outside this repo / Kaggle. Data is competition + non-commercial/academic use only.
2. **Do not commit secrets** (`kaggle.json`, `access_token`, API keys) or large binaries (`data/official_dataset/**/*.npz`, `data/raw/*.zip`, checkpoints). Respect `.gitignore`.
3. **Prefer official APIs**: load with `sources/participant_package_en/src/dataloader.py` (`load_dataset`); score with `src.ocf.score`; package with `src.submission`; convert with `kaggle_submission_adapter/convert_to_kaggle.py`.
4. **Treat vendor code carefully**: minimize edits under `sources/participant_package_*` and the adapter. Put new modeling code in repo-owned dirs (`src/` if added, `notebooks/`, `runs/` scripts)—do not fork the official OCF metric.
5. **One PNG per `sample_id`**, mode `L`, 64×64, white-on-black. Upload **`kaggle_submission.zip`** (CSV), never the raw PNG zip.
6. **Balance all three tasks** when designing validation and models. Task3 has the most samples but only 1/3 of the score.
7. **Smoke-test on `data/demo_dataset` first**, then scale to `data/official_dataset`.
8. **Do not privately share competition code/data** outside the team (competition rules). Public forum sharing is OK if made available to all participants.
9. **External data/models** must be publicly equally accessible (or meet Reasonableness Standard)—document every third-party asset and license in the run notes.
10. **Ask before** force-push, deleting official data, submitting to Kaggle, or changing competition-critical scoring/submission code.

## Default workflow

```text
1. pip install -r requirements.txt
2. EDA / prototype: notebooks/01_eda_baseline.ipynb (demo data)
3. Train: sources/participant_package_en/example or custom trainer → runs/<name>/
4. Predict → PNG submission.zip under submissions/<name>/
5. Convert → kaggle_submission.zip
6. Local OCF on a held-out train split before any Kaggle upload
```

## Doc map

| Doc | Use when |
|---|---|
| `docs/competition.md` | Problem, tasks, metric, prizes |
| `docs/data.md` | Splits, NPZ schema, loaders |
| `docs/modeling.md` | Baselines, pitfalls, validation |
| `docs/submission.md` | PNG → Kaggle CSV pipeline |
| `docs/compliance.md` | Rules, licenses, eligibility |
| `reports/ds_audit_report.md` | Full onboarding audit |

## Success criteria for a modeling change

- Runs on demo data without path hacks
- Produces valid 64×64 `L` PNGs for all required sample IDs when predicting
- Reports **per-task** and **equal-mean** local scores when validating
- Leaves `sources/**` OCF implementations behaviorally unchanged
- Updates run notes (hyperparams, `bin_ms`, trial pooling, seeds) under `runs/<name>/` or the notebook
