# Agent instructions — SiClink BCI Challenge

Read this before changing code, data paths, notebooks, or submissions.
Longer references live under `docs/`. Cursor rules in `.cursor/rules/` reinforce the same constraints.

## What this repo is

Kaggle competition: reconstruct **64×64** grayscale Chinese-character images from mouse visual-cortex spikes.

- URL: https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge
- Metric: **OCF** (0–100); final score = equal mean of Task1/2/3 means (not sample-count weighted)
- Deadline: **2027-01-20 10:00 UTC**
- Submission limit: **1 per team per day (UTC)**; max team size **5**
- **Submit gate:** `ALLOW_KAGGLE_SUBMIT = False` (hard assert) until the user explicitly unlocks

## Official evaluation canon (keep in sync with host page)

Full text + agent checklist: **`docs/evaluation.md`** (update that file when Kaggle Evaluation text changes, then refresh this section).

**OCF (0–100):** PNG `uint8` → `/255` float; GT binarize at **128**; align ref with rot **±10°**, trans **±2 px**, smooth warp ≤2 px; multi-scale **σ ∈ {1,2,4}**, orientations **0/45/90/135°**; score = overlap / union contour energy. Exact match → 100; blank vs character → 0. Local official code: `src/ocf/ocf_native.py` (CPU), `src/ocf/ocf_cuda.py` (GPU), API `src.ocf.score` — **do not fork**.

**Aggregation:** \(N_1=2720\), \(N_2=5496\), \(N_3=21984\); \(S_j=\mathrm{mean}_i s_{j,i}\); \(S_{\mathrm{final}}=(S_1+S_2+S_3)/3\) (**not** N-weighted). All **30,200** samples are public LB; **no private holdout**.

**Update 2026-12-25, Task 4 (novel glyphs):** \(S_{\mathrm{final}}=(S_1+S_2+S_3)/3+0.5\,S_4\), max **150**. 600 samples (`test_task4_pic0-299` mice1, `300-599` mice2), new `session6`. New submissions need **30,800** rows for all four tasks in one file; the older 30,200-row format scores 0 on Task 4. Details: `docs/evaluation.md`.

**Submission:** Build `submission.zip` with root `task1/` / `task2/` / `task3/` and one **64×64** mode-`L` PNG per `sample_id` (`test_task{k}_pic{i}.png`). Convert with `sources/kaggle_submission_adapter/convert_to_kaggle.py` → upload **`kaggle_submission.zip`** only (`sample_id`,`prediction` base64 PNG; 30,200 rows). Never upload the PNG zip. `sample_submission.csv` is black placeholders.

Local CV must use PNG-parity scoring (`siclink.metrics.eval_ocf_uint8` or equivalent `pred/255` + `gt>=128` before `src.ocf.score`).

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
5. **One PNG per `sample_id`**, mode `L`, 64×64, white-on-black, exact IDs `test_task{1,2,3}_pic*`. Upload **`kaggle_submission.zip`** (CSV), never the raw PNG zip.
6. **Balance all three tasks** when designing validation and models. Task3 has the most samples but only 1/3 of the score (`docs/evaluation.md`).
7. **Smoke-test on `data/demo_dataset` first**, then scale to `data/official_dataset`.

### Cloud GPU anti-waste contract (hard)

1. **Zero cloud R&D:** Never start/connect a cloud GPU until a standalone script has **already** trained on local Mac `MPS` (`mice1` Fold-0, **0** validation subsampling, `>=300k` trainable params, decreasing loss logged) and beaten `runs/autoresearch/CHAMPION.json` by **`>= +0.5` OCF** on that fold/task.
2. **No proxies:** Do not replace a requested neural architecture with linear/CSLS/PCA proxies, or evaluate on `n < full_fold` validation. Assert param counts and full fold sizes (`Val-S1=340`, `Val-S2=2408`, `Val-S3=7224` per mouse) in code.
3. **Gate full refit:** Never run full `87,936`-trial refit or `30,200` packaging unless **2-fold CV** already beats `CHAMPION.json` with **`Δ >= +0.30`** and **`z >= 2.5`**.
4. **Auto-terminate ($0 idle):** Every RunPod job must use `timeout` + `trap EXIT` that syncs artifacts to Mac, wipes `/workspace/siclink/data`, and **terminates** the pod (remove — no stopped volume fees). Prefer local `MPS` until the cloud gate clears.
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
| `docs/evaluation.md` | **Host Evaluation/Submission canon** — update when Kaggle text changes |
| `docs/submission_log.md` | **Daily Kaggle submit log** — write the entry before every submit |
| `docs/research_status_lb4789.md` | **Live LB ≈47.89** — winning engines, post-121 kills, bans (update when LB/stack changes) |
| `docs/competition.md` | Problem, tasks, metric, prizes |
| `docs/data.md` | Splits, NPZ schema, loaders |
| `docs/modeling.md` | Baselines, pitfalls, validation |
| `docs/submission.md` | PNG → Kaggle CSV pipeline |
| `docs/compliance.md` | Rules, licenses, eligibility |
| `reports/ds_audit_report.md` | Full onboarding audit |
| `reports/evaluation_compliance_standing.md` | Dataset/notebook standing vs Evaluation text |

## Success criteria for a modeling change

- Runs on demo data without path hacks
- Produces valid 64×64 `L` PNGs for all required sample IDs when predicting
- Reports **per-task** and **equal-mean** local scores when validating
- Leaves `sources/**` OCF implementations behaviorally unchanged
- Updates run notes (hyperparams, `bin_ms`, trial pooling, seeds) under `runs/<name>/` or the notebook
