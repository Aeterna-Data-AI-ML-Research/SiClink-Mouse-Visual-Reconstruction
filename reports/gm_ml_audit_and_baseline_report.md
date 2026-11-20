# GM / ML audit & Fold-0 baseline report

**Date:** 2026-11-20  
**Guardrails:** `ALLOW_KAGGLE_SUBMIT=False`; no vendor edits; uint8 PNG-parity OCF; inductive vs transductive tagged separately.

Artifacts:
- `reports/dataset_verification.json`
- `reports/deep_audit_metrics.json`
- `runs/exp00_ml_baselines/demo_fold0/metrics.json`
- `runs/exp00_ml_baselines/official_fold0/metrics.json` (mice1 spot-check)
- Package: `siclink/` (top-level; avoids clash with vendor `src/`)

---

## 1. Compliance & official DDPM audit

### Inductive vs transductive
Rules allow public equally-accessible external data (e.g. fonts) if documented. They do **not** clearly ban unlabeled test-block statistics. Team convention (`docs/compliance.md`):

| Tag | Meaning |
|---|---|
| **Inductive** | Fit on train only; each test sample independent |
| **Transductive** | May use unlabeled test-block cov (CORAL/ZCA) or block assignment (Sinkhorn/Hungarian) |

Do not mix tags in a single leaderboard claim.

### LB mechanics
All **30,200** test samples are scored on the **public** LB (no private holdout). Final = equal mean of task means (not N-weighted). Partial public/private lore does **not** apply—optimize all three tasks equally.

### Official DDPM (`sources/participant_package_en/example/`)
| Aspect | Behavior | Critique |
|---|---|---|
| Features | `count_spikes` @ **50 ms**, `log1p` | Coarse; discards V1 latency (~30–110 ms) |
| Mouse/session | Per `(mouse,session)` for T1/T3; across-sessions pool for T2 | Good mouse separation; weak day alignment |
| Val split | Picture-grouped 10% | Correct vs random-sample leak |
| Loss | Diffusers DDPM velocity | **≠ OCF**; blurry samples hurt contours |
| Trial pooling | Average counts over trials in `count_spikes` | No SNR-aware $T$-temperature / MBR |
| Missing | Session5 CORAL, stroke/OCF loss, integer-count VST ablations | Primary upgrade targets |

### External font priors
Allowed if public + equally accessible; document license. Prefer as **inductive** stroke prior / codebook, not test-time private assets.

---

## 2. Six empirical findings (official numbers)

### (1) Target 4× uniformity & closed-set bijection
- Every train block: `bincount(target)==4` for all **2748** glyphs (`all_blocks_strictly_4=True`).
- `mice1` ∩ `mice2` target IDs = **2748** (shared `pictures.npz`).
- ⇒ Task2/Task3 are **2748 samples/block** closed-set over the same glyph bank; Task1 is the open-set axis.

### (2) Binary clipping vs counts / Anscombe
- Official `SpikeDataset`: **binary presence** `{0,1}` per bin.
- Official `count_spikes`: **integer counts** then ÷ trials.
- At `bin_ms=10`: frac bins with count≥2 ≈ **1.3% (mice1)** vs **2.8% (mice2)**.
- Mean unit rate ≈ **13.5 Hz (mice1)** vs **21.3 Hz (mice2)**.
- Median Fano ≈ **1.68 / 1.60** (super-Poisson).
- Skewness of positive counts drops with bin width; Anscombe/log1p reduce skew (e.g. mice2 @25 ms: raw 2.22 → Anscombe 1.64 → log1p 1.41).
- ⇒ Prefer **integer counts + Anscombe/log1p**, not dataloader binary, for linear decoders.

### (3) V1 latency, SNR, noise correlations
- PSTH peaks: **mice1 ~105–111 ms**; **mice2 ~39–40 ms** (onset ~31 ms).
- Per-unit SNR (signal var across glyphs / noise var across 4 repeats): mean ≈ **0.31** both mice; p90 ≈ **0.43–0.46**.
- Noise-corr max eigenvalue ≈ **12.8 (mice1)** / **11.1 (mice2)**; ~23–26% of eigenvalues > 1.
- ⇒ Multi-unit **Ledoit–Wolf whitening** is justified; temporal windows should cover mouse-specific peaks.

### (4) `sample_ids` timeline & cortical state
- IDs are sequential labels (`train_pic*`, `test_task*_pic*`), **not** a proven continuous physiological clock across train+task3+task1 interleaving in one stream.
- Pop-rate ACF lag1–20 on train order is **near 0** (no strong arousal autocorrelation in sample order).
- ⇒ Do not overfit “state tracking” until a stronger chronological proof; optional pop-rate scalar is still cheap.

### (5) Cross-day drift (session5 / Task2)
- Dead units `<0.1 Hz`: **0%** in probed sessions.
- Mean corr(session5, sessions1–4): **mice1 ≈ 0.963**; **mice2 ≈ 0.769** (mice2 session4 is an outlier vs others ~0.24–0.32).
- Per-vector z-score did not materially change session5 alignment in this probe.
- ⇒ Task2 needs **within-mouse** session alignment (quantile/CORAL/ZCA), especially mice2; keep **transductive** CORAL tagged separately.

### (6) OCF math, glyph geometry, floors
- Pred: float `[0,1]`; ref: binary at **128**; CPU native alignment ±10° / ±2 px + limited warp; **not** end-to-end differentiable.
- Glyphs: **256** gray levels (anti-aliased), ink frac ≈ **19.5%**, active bbox **`[11:54, 15:53]`**.
- SVD ranks (90/95/99%): **142 / 206 / 359**.
- OCF floors (uint8 path): self (AA vs bin ref) ≈ **70.8**; random pair ≈ **11.3**; black = **0**; mean glyph ≈ **0.76**.
- ⇒ Thresholded stroke reconstructions beat blurry MSE means; crop+SVD subspace is enough for strong linear baselines.

---

## 3. Fold-0 baseline table

### Demo (`runs/exp00_ml_baselines/demo_fold0`) — smoke only
Unweighted mouse macro (inductive ridge):

| Pipeline | S1 | S2 | S3 | Equal_Mean |
|---|---:|---:|---:|---:|
| trivial black | — | — | 0.0 | — |
| trivial mean_bin128 | — | — | 12.6 | — |
| ridge binary 1 ms | 11.4 | 89.4 | 89.4 | 63.4 |
| ridge binary 10 ms | 11.1 | 87.8 | 87.8 | 62.2 |
| ridge counts 10 ms | 11.2 | 87.8 | 87.8 | 62.3 |
| ridge multires Anscombe | 11.2 | 89.1 | 89.1 | 63.2 |

**Caveat:** demo has 1 repeat/session ⇒ S2/S3 proxies leak / collapse; high S2/S3 are **not** official estimates.

### Official spot-check (`official_fold0`, mice1, n_fit=96, n_val=24)
| Pipeline | S1 | S2 | S3 | Equal_Mean |
|---|---:|---:|---:|---:|
| ridge multires Anscombe (inductive) | **6.97** | **11.02** | **10.23** | **9.41** |

Interpretation: with real glyph holdouts + limited train, linear ridge is a **low floor**; closed-set / MBR and deep models should lift S2/S3 sharply; S1 remains hardest.

Full official ablation grid: re-run `python scripts/run_baseline_cv.py --official` (fast mode) when compute allows; current spot-check proves pipeline + PNG-parity scoring on official data.

---

## 4. Architecture plan (`exp01`–`exp03`)

### exp01 — Inductive multi-task encoder
- Per-mouse towers (134 vs 78); **Anscombe** counts @ 5–10 ms in latency windows (mice1 ~60–180 ms, mice2 ~25–80 ms) + coarse 50 ms + pop-rate scalar.
- Session embedding / FiLM; dynamic $T\in\{1,4,20\}$ pooling with $\log T$ token.
- Heads: (a) SVD/crop pixel logits + OCF-proxy / Dice; (b) contrastive glyph retrieval for seen-set.
- Val: Fold protocol `siclink.validation` equal-mean.

### exp02 — Closed-set Bayes / MBR (S2/S3)
- Shrinkage LDA / temperature-scaled classifier $\tau(T)$ over 2748 glyphs.
- Decodes: Top-1 vs prob-blend vs **MBR-OCF** over top-M with cached pairwise OCF.
- Compare to exp01 generative head under equal-mean.

### exp03 — Tagged transductive Task2
- Unlabeled session5 CORAL/ZCA / optimal transport assignment.
- Report **separately** from inductive LB candidate; use only if rules clarification allows.

---

## 5. Verification checklist

| Check | Status |
|---|---|
| `pytest tests/test_siclink_core.py` | Pass (6) |
| `scripts/verify_dataset.py` | Pass demo+official |
| `scripts/audit_hypotheses.py --official` | Wrote `deep_audit_metrics.json` |
| Demo baselines | Wrote `demo_fold0/metrics.json` |
| Official spot-check | Wrote `official_fold0/metrics.json` |
| Notebooks 01/02 demo execute | 01 done; 02 via nbconvert |
| No `sources/` edits / no submit zips | Required |
