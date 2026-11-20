# Standing vs host Evaluation / Submission text

**Date:** 2026-11-20  
**Policy:** No Kaggle upload (`ALLOW_KAGGLE_SUBMIT=False`).  
**Canon (agents):** `docs/evaluation.md` ← update when host page changes; mirrored in `AGENTS.md` + `.cursor/rules/`.

This report maps each host Evaluation requirement to our **dataset**, **scoring code**, and **notebooks**, then grades readiness.

---

## 1. Requirement matrix

| Host requirement | Dataset / code | Notebooks (`01`, `02`) | Status |
|---|---|---|---|
| Pred PNG uint8 → `/255` | `siclink.metrics.uint8_to_submission_float`; official `score` | `01` `eval_ocf`; `02` uses `eval_ocf_uint8` | **Compliant** |
| GT binarize @ **128** | `eval_ocf_uint8` → `gt >= 128` | Same | **Compliant** |
| Align ±10° / ±2 px + warp ≤2 | Vendor `ocf_native` / `ocf_cuda` (untouched) | Call official `src.ocf.score` only | **Compliant** |
| σ ∈ {1,2,4}; orients 0/45/90/135 | Vendor OCF | Indirect via API | **Compliant** |
| Exact match 100; blank vs char 0 | Tests: crisp ~100, black = 0 | `01`/`02` trivial floors | **Compliant** |
| \(N_1=2720, N_2=5496, N_3=21984\) | Official verify: **2720 / 5496 / 21984** (sum **30200**) | Demo has tiny Nj; scripts use official counts when `--official` | **Compliant (official)** |
| \(S_j = \mathrm{mean}_i s_{j,i}\) | Per-task means in metrics / baselines | Reported in `02` metrics | **Compliant** |
| Final \((S_1+S_2+S_3)/3\) | `equal_mean`; gates forbid N-weight headline | `02` prints equal_mean | **Compliant** |
| All 30,200 public; no private | Documented in `docs/evaluation.md` | Stated in notebook headers | **Compliant (docs)** |
| `submission.zip` layout task1/2/3 + IDs | Documented; packager path known | **Not built** in notebooks | **Documented only** |
| Convert → `kaggle_submission.zip` CSV | Adapter present; dry-run not run on full set | Blocked by assert | **Documented only** |
| Upload `kaggle_submission.zip` only | Hard assert False everywhere | Same | **Blocked (intentional)** |

---

## 2. Dataset standing (vs Evaluation Nj + image contract)

From `reports/dataset_verification.json` (official):

| Check | Host expects | We have | Verdict |
|---|---|---|---|
| Task1 samples | 2,720 | 2,720 (8 blocks) | Pass |
| Task2 samples | 5,496 | 5,496 (2 blocks, session5) | Pass |
| Task3 samples | 21,984 | 21,984 (8 blocks) | Pass |
| Total test | 30,200 | 30,200 | Pass |
| Image size | 64×64 | catalog `image_size=[64,64]`; `pictures.npz` `(2748,64,64)` | Pass |
| Glyph bank | shared train pictures | 2,748 uint8 glyphs | Pass |
| Units | — | mice1=134, mice2=78 | Pass |
| Trials | T1=20, T2=4, T3=1 | Trial probes match | Pass |
| Schema | window 250 ms, 30 kHz, time_rule | Matches catalog | Pass |

Demo dataset intentionally **does not** match Nj (smoke only). Notebooks default `USE_OFFICIAL=False` — correct for CI, **not** LB-comparable.

---

## 3. Notebook standing (vs Evaluation scoring path)

### Shared guardrails
- `USE_OFFICIAL = False` default  
- `ALLOW_KAGGLE_SUBMIT = False` + `assert`  
- Official loader + `src.ocf.score` (or `eval_ocf_uint8` wrapper)

### `notebooks/01_eda_baseline.ipynb`
| Evaluation concern | Notebook behavior | Standing |
|---|---|---|
| PNG-parity OCF | `eval_ocf`: pred`/255`, ref`>=128` | Aligns with host preprocess |
| Floors (blank=0, etc.) | all_black / mean / mean_bin128 / random glyph | Matches host blank=0 story |
| Equal-mean awareness | Reports OCF means; task analogues | Good for EDA; not full Nj |
| Submission packaging | Explicitly blocked | Correct |

### `notebooks/02_cv_and_ml_baselines.ipynb`
| Evaluation concern | Notebook behavior | Standing |
|---|---|---|
| Equal-mean helper | Uses `equal_mean(S1,S2,S3)` | Matches final formula |
| uint8 path | `eval_ocf_uint8` | Matches host PNG path |
| Demo metrics ~Equal 62–63 | Leakage / tiny vocab | **Not** comparable to LB |
| Official Fold-0 | Deferred to `scripts/run_baseline_cv.py --official` | Spot-check Equal≈**9.4** only |

### Gap vs a real host score
We have **not** produced a full 30,200-PNG `submission.zip` → adapter CSV → scored bundle. Local Equal_Mean proxies ≠ public LB until that dry-run exists (still no upload).

---

## 4. Score standing (local proxies only)

| Source | S1 | S2 | S3 | Equal_Mean | vs Evaluation |
|---|---:|---:|---:|---:|---|
| Host LB | — | — | — | *(empty)* | No public scores yet |
| Black pred | 0 | 0 | 0 | 0 | Matches “blank → 0” |
| Random glyph | ~11 | ~11 | ~11 | ~11 | Chance floor |
| Official ridge spot-check | 7.0 | 11.0 | 10.2 | **9.4** | Valid OCF path; underfit |
| Demo ridge | ~11 | ~89 | ~89 | ~63 | **Do not** treat as LB |

Aggregation used locally matches host: arithmetic mean of three task means.

---

## 5. Compliance gaps to close (still no submit)

1. **Full dry-run packager:** emit `submission.zip` with exact ID ranges + run adapter; validate 30,200 rows / pixel parity — do not upload.  
2. **Replace spot-check** with full Fold-0 official inductive Equal_Mean as Gate-3 baseline.  
3. **CPU vs CUDA OCF** spot-check on a few images when CUDA available (host provides both; we scored CPU-only so far).  
4. Keep agent canon fresh: any host text edit → `docs/evaluation.md` → `AGENTS.md` → `.cursor/rules/*`.

---

## 6. Agent file map (where Evaluation lives)

| File | Role |
|---|---|
| `docs/evaluation.md` | Full host Evaluation/Submission canon + checklist |
| `AGENTS.md` | Short canon + pointer; hard rules |
| `.cursor/rules/siclink-project.mdc` | Always-on scoring/submit rules |
| `.cursor/rules/submission-pipeline.mdc` | Zip/CSV layout + Nj |
| `.cursor/rules/notebooks-eda.mdc` | Notebook OCF + equal-mean + submit assert |
| `docs/competition.md` / `docs/submission.md` | Human-facing summaries |
| This report | Standing snapshot |

**Verdict:** Scoring **math and preprocess path comply** with the Evaluation text; **official dataset Nj match**; notebooks **correctly wire OCF and block submit**. We are **not** submission-ready for LB because the full PNG→CSV artifact dry-run and a full official Fold-0 score are still pending — by design until unlock.
