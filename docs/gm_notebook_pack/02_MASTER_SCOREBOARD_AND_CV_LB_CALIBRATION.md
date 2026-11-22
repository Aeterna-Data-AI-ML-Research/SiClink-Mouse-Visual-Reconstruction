# 02 — Master Scoreboard & CV↔LB Calibration

- **AUTHORITY:** `PRIMARY CANON`
- **ROLE:** Single numeric source of truth
- **AS_OF_UTC:** `2026-11-21`
- **SUPERSEDES:** All prior ScClink Gemini chat threads (Setup / Abort A40 / Exp05 Decision / meta list_sources)
- **COMPILER:** `scripts/build_gm_notebook_pack.py`
- **REPO_ROOT:** SiClink BCI Challenge local workspace
- **SAFETY:** No NPZ / glyph pixels / predictions / tokens in this pack.
- **SUBMIT_GATE:** `ALLOW_KAGGLE_SUBMIT = False` remains the repo hard lock (does **not** mean zero historical Kaggle uploads).

---

## Live Public Leaderboard (as of 2026-11-21)

- **Our live Public LB score: `22.63617`** (Kaggle submission ref **`58677524`**, status COMPLETE).
- Artifact: `submissions/exp05_inductive/kaggle_submission.zip`
- **SHA256:** `2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b`
- 14-pt verify: `reports/notebook_14pt_verify.json` → **14/14 PASS**
- Current **#1 Public LB:** `35.33859` (gap = **`-12.70242` OCF**).

**Shipped pixels are 100% `exp03` inductive floor.** `submissions/exp05_inductive/` Pareto-fell-back to `exp03` on **all 3 tasks** because `exp05` lost every task floor (`winners={"task1": "exp03", "task2": "exp03", "task3": "exp03"}` from `runs/exp05_inductive/metrics.json`).

`ALLOW_KAGGLE_SUBMIT = False` remains the **repo code safety lock**, not a claim of zero historical uploads. `runs/exp05_inductive/metrics.json` still records `submit_executed: false` (CV artifact); `submissions/exp05_inductive/README.md` records `submit_executed: True` after user unlock.

## Authoritative CV ledger (programmatic)

| Stage | S1 | S2 | S3 | Equal_Mean | Source |
|---|---:|---:|---:|---:|---|
| exp03 Fold-0 (`session4` holdout) | 19.86678 | 26.79808 | 18.03601 | **21.56696** | `runs/exp03_inductive/metrics.json` |
| exp03 Fold-1 (`session3` holdout) | 19.98366 | 20.53380 | 17.80119 | 19.43955 | same |
| **exp03 2-fold mean floors** | **19.92522** | **23.66594** | **17.91860** | **20.50325** | `runs/exp05_inductive/metrics.json` → `exp03_floors_2fold` |
| Packaged task score estimate | 19.92522 | 23.66594 | 17.91860 | 20.50325 | same (`packaged_*`) |
| exp05 2-fold (did not promote) | 19.56346 | 22.51382 | 17.37397 | 19.81708 | same → `exp05_2fold` |
| **Public LB (live)** | — | — | — | **22.63617** | Kaggle ref `58677524` |

## CV → LB calibration bridge

- Fold-0 EM `21.56696` → LB `22.63617` = **`+1.06921` OCF** (full 4-session / 16-repeat refit lift over Fold-0).
- 2-fold mean EM `20.50325` → LB `22.63617` = **`+2.13292` OCF** (refit lift over 2-fold CV).
- Empirical takeaway: local PNG-parity OCF + equal-mean tracks host within ~1–2 points; full-bank refit adds measurable lift over session-holdout CV.

## Task-decoupled promotion floors (exp06 gates)

Because `S_final = (S1+S2+S3)/3`, promote a new head for task *k* **iff** its **2-fold CV** beats the exp03 2-fold floor on that task:

- Promote Task1 iff `S1 > 19.92522`
- Promote Task2 iff `S2 > 23.66594`
- Promote Task3 iff `S3 > 17.91860`

Otherwise keep shipping the exp03 bank glyph for that task (Pareto floor guarantee).

## Per-mouse + Top-k headroom (exp03 Fold-0 / Fold-1)

### fold0 (heldout `session4`)

| Mouse | S1 | S2 | S3 | EM |
|---|---:|---:|---:|---:|
| mice1 | 20.5616 | 29.1385 | 19.1227 | 22.9409 |
| mice2 | 19.1720 | 24.4577 | 16.9493 | 20.1930 |

Top-k retrieval accuracy:

| Mouse | Task | Top-1 | Top-5 | Top-20 | n |
|---|---|---:|---:|---:|---:|
| mice1 | S2 | 10.88% | 28.99% | 53.36% | 2408 |
| mice1 | S3 | 2.98% | 9.93% | 22.58% | 7224 |
| mice2 | S2 | 5.77% | 17.03% | 34.97% | 2408 |
| mice2 | S3 | 1.73% | 6.02% | 14.98% | 7224 |

### fold1 (heldout `session3`)

| Mouse | S1 | S2 | S3 | EM |
|---|---:|---:|---:|---:|
| mice1 | 21.9561 | 20.9742 | 19.1790 | 20.7031 |
| mice2 | 18.0112 | 20.0934 | 16.4234 | 18.1760 |

Top-k retrieval accuracy:

| Mouse | Task | Top-1 | Top-5 | Top-20 | n |
|---|---|---:|---:|---:|---:|
| mice1 | S2 | 6.02% | 15.99% | 32.10% | 2408 |
| mice1 | S3 | 4.15% | 11.75% | 25.42% | 7224 |
| mice2 | S2 | 5.56% | 16.53% | 35.76% | 2408 |
| mice2 | S3 | 1.72% | 5.43% | 12.93% | 7224 |

**Headroom read:** mice2 trails mice1 on most OCF slices; S3 Top-1 remains low (single-trial noise). Closed-set Top-20 ≫ Top-1 ⇒ MBR / likelihood rerank still has room.

## Neighbor baselines (Fold-0)

- `exp02_rankgauss` Fold-0 EM = `20.54463` (S1=19.33501, S2=25.08110, S3=17.21777)
- `exp00_v2` best inductive EM = `16.46561`

