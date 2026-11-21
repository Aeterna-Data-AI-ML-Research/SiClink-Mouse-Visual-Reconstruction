# LB compare, local simulation, and submit gates

**Status:** `ALLOW_KAGGLE_SUBMIT = False` — no upload performed.  
**LB fetch (2026-11-20):** Public leaderboard page shows **no scored rows** (empty table; competition still early). No `kaggle.json` locally, so API pull unavailable. Re-fetch after credentials + Join.

## Live LB vs us

| Source | Equal_Mean | Notes |
|---|---:|---|
| Public LB (browser) | — | Empty / no published scores yet |
| Black / sample_submission | 0.0 | Format-valid, metric-zero |
| Mean glyph prior | ~0.8 | Soft ink crushed by OCF |
| Random glyph bank | ~11.3 | Closed-set chance floor |
| **Our official ridge spot-check** | **9.41** | mice1, n_val=24, underfit |
| Demo ridge (do not trust) | ~63 | Leakage / tiny vocab |

Until someone posts a public score, the only hard anchors are **local OCF floors** and our **Fold-0 proxies**.

## Simulated LB bands (inductive unless tagged)

Equal_Mean = (S1+S2+S3)/3. Full table in `reports/lb_simulation.json`.

| Scenario | S1 | S2 | S3 | Equal | Role |
|---|---:|---:|---:|---:|---|
| Ridge spot-check (actual) | 7.0 | 11.0 | 10.2 | **9.4** | Proven local floor |
| Ridge full-fit (projected) | 12 | 18 | 16 | **15** | Next inductive milestone |
| Closed-set + MBR (proj.) | 14 | 45 | 36 | **32** | S2/S3 lift |
| Official DDPM (proj.) | 20 | 28 | 25 | **24** | Blurry diffusion risk |
| exp01 encoder (proj.) | 28 | 40 | 38 | **35** | Latency + stroke loss |
| exp01+02 target (proj.) | 32 | 55 | 48 | **45** | First serious LB aim |
| + transductive S2 (tagged) | 32 | 62 | 48 | **47** | Report separately |

Trap: S3-only model (8 / 15 / 50) → Equal **24** but N-weighted **40**. Equal-mean punishes Task1/2 neglect.

## Gates (keep score high + pass tests) — no submit until all green

### Gate 0 — Hard stop
- `assert ALLOW_KAGGLE_SUBMIT is False` in every script/notebook.
- No `sources/**` edits; no secrets/binaries committed.

### Gate 1 — CI / smoke (must pass every PR)
1. `pytest tests/test_siclink_core.py`
2. `python scripts/verify_dataset.py` (demo; official optional nightly)
3. Headless execute `notebooks/01_eda_baseline.ipynb` + `02_cv_and_ml_baselines.ipynb` with `USE_OFFICIAL=False`

### Gate 2 — Submission artifact validity (dry-run only)
Without uploading, build zip locally and assert:
- Exactly **30,200** `sample_id`s matching catalog test IDs
- Each PNG: mode **L**, **64×64**, uint8; adapter → `kaggle_submission.zip`
- Round-trip: PNG → `/255` → `src.ocf.score` matches in-memory uint8 path (±1e-6 mean)
- File size sanity: no empty / all-black accidental dump (`mean ink > 0` on ≥99% preds)

### Gate 3 — Pareto per-task non-degradation (inductive Fold-0)
Config: `configs/promotion_gates.yaml` (via `siclink.gates`). Promote only if **all** hold vs prior best inductive:
| Check | Rule |
|---|---|
| Equal_Mean | ≥ prior best **+ 0.5** (with paired bootstrap 95% CI logged) |
| S1 protect | ≥ `max(12.0, prior_S1 − 1.0)` |
| S2 / S3 | ≥ prior − 1.5 each (allows closed-set lifts without cross-task caps) |
| Mice | `mice{1,2}_equal ≥ prior_mice − 1.0` |
| Tag | Primary track = **inductive**; transductive logged separately |

Removed artificial caps (`max−min≤15`, `S1≥0.7×S3`, `|mice1−mice2|≤10`).

### Gate 4 — Model-class gates
- Linear/ridge: require Anscombe or log1p beat binary @ same `bin_ms` on Fold-0 S2+S3 mean
- Closed-set: MBR ≥ Top-1 ≥ blend on S2 (else skip MBR complexity)
- Generative: thresholded/crisp decode ≥ raw float MSE decode on OCF
- DDPM/exp01: reject if Equal_Mean < ridge full-fit gate (**~15**) after comparable train budget

### Gate 5 — Human unlock (only when you say submit)
1. Gates 1–4 green on official Fold-0 (not demo)
2. Dry-run zip validated
3. Flip `ALLOW_KAGGLE_SUBMIT` in **one** controlled script for one upload
4. Cap: **1 submit/team/day UTC** — use for real lifts only (≥ +1 Equal_Mean local vs last uploaded family)

## Immediate next actions (still no submit)
1. Add `kaggle.json` (local, gitignored) and re-pull LB when rows appear
2. Run full Fold-0 inductive ridge on official (replace spot-check) → set Gate-3 baseline number
3. Implement Gate-2 dry-run validator script before any upload path
