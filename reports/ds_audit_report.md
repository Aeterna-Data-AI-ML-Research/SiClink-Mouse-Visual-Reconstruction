# DS Audit Report — SiClink Mouse Visual Reconstruction BCI Challenge

| Field | Value |
|---|---|
| Competition | [SiClink Mouse Visual Reconstruction BCI Competition](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge) |
| Host | Global SiClink (Shanghai) |
| Report date | 2026-11-20 |
| Repo root | `/Volumes/pics/kaggle/SiClink/Untitled` |
| Data download | Complete (87 files, ~249.7 MB uncompressed; 233 MB zip) |
| Audience | Data science audit / onboarding |

---

## 1. Executive summary

This is a **neural decoding → image reconstruction** competition: map multi-unit spike trains from mouse visual cortex to **64×64** Chinese-character glyphs. Evaluation uses **OCF (Oriented Contour Fidelity)**, which rewards stroke/contour agreement under small rigid + limited non-rigid alignment—not pixel MSE alone.

Three equally weighted generalization axes are tested:

1. **Unseen characters** (same sessions, 20-trial averages available)
2. **Cross-day** recordings (`session5`) of **seen** characters (4 trials)
3. **Single-trial** reconstruction of seen characters (no averaging)

There is **no private holdout**: all **30,200** test samples score the public leaderboard. Prize eligibility still depends on rules compliance and sponsor verification (code/materials delivery). Cash pool **USD 10,000** (top 10); deadline **2027-01-20 10:00 UTC**.

**Immediate recommendation:** use the official `load_dataset` loader + local OCF for validation; start with demo data; then train the bundled conditional DDPM or a lighter linear/CNN baseline; convert submissions only via the official adapter.

---

## 2. Problem statement (as defined by host)

- **Input:** spike events (aligned to stimulus onset, 0–250 ms, recorded at 30 kHz) for 134 units (`mice1`) or 78 units (`mice2`).
- **Output:** one **uint8** grayscale PNG per `sample_id`, mode `L`, **64×64**, white character on black background.
- **Supervision:** train set includes ground-truth images in `train/pictures.npz` (2,748 unique glyphs) referenced by per-sample `target` indices.
- **Hard constraint:** exactly **one image per sample**, not per trial. For task1/task2, any subset/combination of repeated trials is allowed.

Chinese characters amplify contour errors (shared radicals, stroke topology). OCF is intentionally contour-oriented.

---

## 3. Experimental design & splits

### 3.1 Subjects and sessions

| Mouse | Units | Train / Task1 / Task3 sessions | Task2 session |
|---|---:|---|---|
| `mice1` | 134 | session1–4 | session5 (cross-day) |
| `mice2` | 78 | session1–4 | session5 (cross-day) |

Unit indices are **consistent across sessions for the same mouse**.

### 3.2 Within-session stimulus schedule

Per session:

- 2,748 **seen** characters × 5 repeats
- 340 **unseen** characters × 20 repeats  
- Total: **20,540 trials / session**

### 3.3 Competition split table

| Split | Directory | Sessions | Characters | Trials / sample | Samples | Trials |
|---|---|---|---|---:|---:|---:|
| Shared train | `train/` | mice1&2, s1–4 | 2,748 seen | 1 (4 of 5 repeats stored as separate samples) | **87,936** | 87,936 |
| Task 1 | `test/task1/` | mice1&2, s1–4 | 340 unseen | 20 grouped | **2,720** | 54,400 |
| Task 2 | `test/task2/` | mice1&2, s5 | 2,748 seen | 4 grouped | **5,496** | 21,984 |
| Task 3 | `test/task3/` | mice1&2, s1–4 | 2,748 seen | 1 (held-out 5th repeat) | **21,984** | 21,984 |
| **Test total** | `test/` | all 10 | — | — | **30,200** | **98,368** |

**Audit note:** final score = mean of three **task means** (equal 1/3 weights). Task 3 has ~8× more samples than Task 1, but does **not** dominate the leaderboard because aggregation is **not** sample-count-weighted. Optimizing only Task 3 is a strategic error.

---

## 4. Data assets on disk (this repo)

| Asset | Path | Size (approx.) | Role |
|---|---|---|---|
| Kaggle zip | `data/raw/siclink-mouse-visual-reconstruction-bci-challenge.zip` | 233 MB | Source archive |
| File manifest | `data/raw/kaggle_files_manifest.json` | — | 87-file inventory |
| Official dataset | `data/official_dataset/` | ~247 MB | Full train/test NPZs + `catalog.json` |
| Demo dataset | `data/demo_dataset/` | ~12 MB | Smoke tests (8 train + 2/task) |
| English package | `sources/participant_package_en/` | code + docs | Loader, OCF, DDPM example |
| Chinese package | `sources/participant_package_zh/` | code + docs | Same materials (ZH docs) |
| Kaggle adapter | `sources/kaggle_submission_adapter/` | ~4 MB | `convert_to_kaggle.py` + `sample_submission.csv` |

**Extraction note:** the zip’s `_/参赛者包和案例/` tree was remapped to `sources/participant_package_zh/` because Chinese path components failed on this volume (`Invalid argument`). English + official dataset paths are ASCII-safe.

### 4.1 Raw NPZ schema (verified)

`train/mice1/session1.npz` keys:

| Key | Shape (example) | Dtype | Meaning |
|---|---|---|---|
| `sample_ids` | `(10992,)` | `<U32` | e.g. train sample IDs |
| `group_ptr` | `(10993,)` | `int64` | CSR-like sample → trial range |
| `trial_ptr` | `(10993,)` | `int64` | trial → spike-event range |
| `spike_samples` | `(N_spikes,)` | `int32` | sample-index offsets within 250 ms @ 30 kHz |
| `unit_index` | `(N_spikes,)` | `int32` | which unit fired |
| `target` | `(10992,)` | `int64` | index into `pictures.npz` (**train only**) |

`train/pictures.npz`: key `images` → `(2748, 64, 64) uint8`.

`catalog.json` declares `window_ms=250`, `stimulus_ms=250`, `sample_rate_hz=30000`, `image_size=[64,64]`, plus one block entry per NPZ.

**Do not hand-parse** for modeling unless needed: use `sources/participant_package_en/src/dataloader.py` → `load_dataset(root, split=..., task=..., bin_ms=1)` which yields binary matrices `(n_trials, n_units, n_time_bins)`.

---

## 5. Evaluation protocol (OCF)

### 5.1 Preprocessing

- Prediction PNG: `uint8` → float `/255` in `[0, 1]` (grayscale retained).
- Reference: binarize at **128** (stroke=1, background=0).

### 5.2 Alignment

Constrained registration of reference to prediction: rotations **±10°** (2° steps), translations **±2 px**, plus limited smooth deformation (`|u|≤2`, `‖∇u‖_F≤0.45`). Official CPU/CUDA code: `src/ocf/ocf_native.py`, `ocf_cuda.py`.

### 5.3 Score

Multi-scale (σ ∈ {1,2,4}) × four orientations (0°,45°,90°,135°) directional contour energy; Jaccard-like overlap of contour energies → **0–100**. Blank prediction vs character → 0; exact match after binarized reference → 100.

### 5.4 Aggregation

\[
S_j = \frac{1}{N_j}\sum_i s_{j,i},\quad
S_{\mathrm{final}}=\frac{S_1+S_2+S_3}{3}
\]

with \(N_1=2720\), \(N_2=5496\), \(N_3=21984\).

### 5.5 Submission container

1. PNG zip: `task1/`, `task2/`, `task3/` at root, `<sample_id>.png`.
2. Convert → `kaggle_submission.zip` with `submission.csv` columns `sample_id,prediction` (base64 PNG). **Upload the CSV zip only.**

---

## 6. Rules highlights (compliance checklist)

| Rule | Detail | Risk if ignored |
|---|---|---|
| Data use | Competition + **non-commercial / academic** only; no redistribution | Disqualification |
| Team size | Max **5**; mergers allowed under submission-budget rules | Ineligibility |
| Submissions | **1 / day / team (UTC)**; **1** final selection | Voided entries |
| Leaderboard | All 30,200 samples public; **no private test** | Overfit public LB still “wins” but verification applies |
| External data | Allowed if public & equally accessible (or Reasonableness Standard) | Prize denial |
| Private sharing | No private code/data sharing outside team | DQ |
| Winner license | Broad **non-exclusive** license of submission materials to SiClink | Must accept to compete for prizes |
| Delivery | On sponsor request (≤10 business days): code, weights, docs sufficient to reproduce | DQ / prize forfeit |
| Eligibility | ≥18 (or majority); sanctions exclusions (Crimea/DNR/LNR/Cuba/Iran/NK, etc.) | Ineligible |
| Governing law | PRC law; SHIAC arbitration (English) | Legal |
| Prizes (gross) | 1st $4k, 2nd $2k, 3rd $1.5k, 4th $1k, 5th $500, 6–10th $200 each | Tax on winners |

---

## 7. Baseline & modeling guidance

### 7.1 Provided baseline

Conditional **DDPM** under `sources/participant_package_en/example/` (`model.py`, `train.py`, `predict.py`), deps in `example/requirements.txt` (`torch`, `diffusers==0.35.2`, …).

### 7.2 Suggested first notebook (shipped)

`notebooks/01_eda_baseline.ipynb`:

1. Load `catalog.json` + demo/official paths  
2. Visualize train glyphs and spike rasters / PSTH-style rates  
3. Compare mice1 vs mice2 unit counts and sparsity  
4. Train-vs-held-out local split for OCF smoke test  
5. Sketch **mean-rate → linear decode** or **nearest-neighbor in spike-rate space** as a floor baseline before DDPM  

### 7.3 Modeling risks / opportunities

| Theme | Observation | Implication |
|---|---|---|
| Heterogeneous units | 134 vs 78 units | Pad/mask or mouse-specific heads |
| Cross-day (Task 2) | Session5 distribution shift | Domain adaptation / session normalization |
| Unseen glyphs (Task 1) | No pixel GT for those IDs | Must generalize stroke structure, not memorize IDs |
| Trial noise (Task 3) | Single 250 ms trial | Denoising / generative models help; averaging unavailable |
| Metric ≠ MSE | OCF cares about oriented contours | Prefer losses that preserve edges/strokes; post-process thresholding carefully |
| Class imbalance of effort | Task3 largest N but equal weight | Balance validation across tasks |

---

## 8. Repo hygiene (DS best practices applied)

- Clear separation: `data/` (datasets), `notebooks/`, `sources/` (vendor packages), `reports/`, `submissions/`, `runs/`, `models/`, `configs/`
- `.gitignore` excludes large NPZs/zip, credentials, checkpoints, AppleDouble `._*` files
- Official binaries documented in `data/official_dataset/README.md` with re-download instructions
- Chinese path remapped to ASCII for portability on this volume
- Submission procedure documented in `submissions/README.md`

**Not committed by default:** `data/official_dataset/**/*.npz`, competition zip, run artifacts. Rehydrate via Kaggle API token (`KAGGLE_API_TOKEN` / `~/.kaggle/access_token`).

---

## 9. Environment & reproducibility notes

- Kaggle CLI verified: `python3 -m kaggle` (v2.2.4); Bearer token auth works against competitions data API.
- Browser session used for overview/data/rules scrape was **logged out**; API account already had data access (download succeeded). Ensure the **same** Kaggle account has accepted rules before submitting.
- Recommended: pin `diffusers==0.35.2` as in official example; record `bin_ms`, seed, and whether task1/2 trials were averaged or attention-pooled.

---

## 10. Recommended 2-week plan

| Day | Work |
|---|---|
| 1 | Run `01_eda_baseline.ipynb` on demo + sample of official train; confirm OCF local score |
| 2–3 | Reproduce official DDPM 1-epoch demo; then short train on official subset |
| 4–5 | Build validation protocol: hold out 1 train session per mouse; score all three task analogues |
| 6–8 | Improve encoder (temporal CNN / Transformer on bins); trial pooling for task1/2 |
| 9–10 | Cross-day alignment (session5): whitening / adversarial / fine-tune |
| 11–12 | Stroke-aware loss or OCF-proxy; threshold/contrast post-process for PNG export |
| 13–14 | Full predict → adapter → 1st Kaggle submit; document reproduction kit |

---

## 11. Open questions for host / forum (if needed)

1. Are character identities aligned across mice (same `pictures.npz` index = same glyph for both mice)? *(Likely yes—shared `pictures.npz`.)*
2. Any restriction on pretrained vision models beyond External Data Reasonableness Standard?
3. Exact definition of “Final Submission” selection UI vs best public score wording in rules (rules say best valid public LB score before deadline).

---

## 12. Audit verdict

| Criterion | Status |
|---|---|
| Competition understanding | Complete (overview, data, rules, metric) |
| All Kaggle files downloaded | **Yes** (87/87) |
| Organized DS layout | **Yes** |
| `.gitignore` for data/secrets/artifacts | **Yes** |
| Starter notebook | **Yes** → `notebooks/01_eda_baseline.ipynb` |
| Blockers | Join/accept rules on the submitting Kaggle account; GPU recommended for DDPM |

**Ready for modeling.** Primary next action: run the starter notebook, then the official example train/predict on `data/demo_dataset`, then scale to `data/official_dataset`.
