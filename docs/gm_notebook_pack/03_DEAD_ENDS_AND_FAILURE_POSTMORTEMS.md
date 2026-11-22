# 03 — Dead Ends & Failure Postmortems

- **AUTHORITY:** `PRIMARY CANON`
- **ROLE:** Anti-regression memory
- **AS_OF_UTC:** `2026-11-21`
- **SUPERSEDES:** All prior ScClink Gemini chat threads (Setup / Abort A40 / Exp05 Decision / meta list_sources)
- **COMPILER:** `scripts/build_gm_notebook_pack.py`
- **REPO_ROOT:** SiClink BCI Challenge local workspace
- **SAFETY:** No NPZ / glyph pixels / predictions / tokens in this pack.
- **SUBMIT_GATE:** `ALLOW_KAGGLE_SUBMIT = False` remains the repo hard lock (does **not** mean zero historical Kaggle uploads).

---

Do **not** re-propose these approaches without beating the documented failure mode with a new ablation.

## A. `fold0_fast` / early exp00 — Equal_Mean ≈ **9.59** (< random ≈ **11.3**)

Source: `reports/fold0_fast_failure_postmortem.md` + `reports/fold0_fast_failure_audit.json`.

# Post-mortem: why `fold0_fast` scored Equal_Mean ≈ 9.59 (< random ≈ 11.3)

**Source metrics:** first completed `runs/exp00_full_official` Fold-0 fast run  
**Audit artifact:** `reports/fold0_fast_failure_audit.json`  
**Submit:** blocked (`ALLOW_KAGGLE_SUBMIT=False`)

## Bottom line

Classification was **not** broken. On mice1 Val-S2, cosine Top-1 over 2,408 seen glyphs was **3.25%** vs chance **0.0415%** (~78× chance). Pure Top-1 **binarized glyph** OCF was **≈17.8**, above random-glyph OCF **≈12.0**.

The **9.59 Equal_Mean** came from **bad decoding / normalization / hybrid M1**, which dragged S2/S3 below the random-glyph floor even though retrieval carried signal.

## Bugs (severity order)

| ID | Issue | Effect |
|---|---|---|
| **B2** | Val-S2 `session4` z-scored with **train-session** μ/σ fallback, not **session4 block-own** unlabeled mean/std | Cross-day rate drift → weak prototypes on S2 |
| **B3** | S2/S3 used **bank ‖ M1 hybrid**; blurry M1 could replace crisp bank glyphs | OCF below random even when Top-1 glyph would beat it |
| **B1** | Features **F≈8041** (5 ms × 50 bins) with Ridge `alpha=30`, `max_fit≈3.5–6k` | p≫n overfitting of 1-trial noise |
| **B4** | Heavy `max_fit` / `max_val` subsampling | Noisy Equal_Mean; not a full Fold-0 estimate |

## Empirical Top-k (audit, n=400 / mouse / task)

Chance Top-1 = 1/2408 ≈ **0.0415%**.

| Mode | Mouse | Task | Top-1 | Top-5 | Top-20 | OCF Top-1 glyph | OCF random |
|---|---|---|---:|---:|---:|---:|---:|
| old_raw | mice1 | S2 | **3.25%** | 9.5% | 20% | **17.83** | 12.02 |
| old_raw | mice1 | S3 | 0.25% | 1.5% | 6.5% | 14.93 | 12.11 |
| old_raw | mice2 | S2 | 0.75% | 2.25% | 7.5% | 13.96 | 12.02 |
| old_raw | mice2 | S3 | 0.75% | 1.5% | 5.25% | 15.09 | 12.11 |
| block_zscore_compact | mice1 | S2 | 2.25% | 7.5% | 19.75% | 17.13 | 12.02 |
| block_zscore_compact | mice2 | S2 | 0.75% | 4.25% | 10.5% | 15.36 | 12.02 |

Interpretation: Top-1 ≫ chance ⇒ **target alignment is OK**. Pure Top-1 glyph OCF > random ⇒ **post-process / M1 hybrid** explains scores < 11.3.

**Do not revive:** train-μ/σ applied to held-out session, blurry M1 hybrid over crisp bank glyphs, or p≫n 5 ms Ridge without compact features.

## B. `exp04` STA-ResUNet — Fold-0 EM **12.58**, S1 **2.91**

Source: `/Users/mz/.cursor/projects/Volumes-pics-kaggle-SiClink-Untitled/agent-transcripts/9be883b3-0099-433a-99b9-4bfd73f32f2a/compaction/segment_004.md` (verbatim RunPod stdout).

| Fold | S1 | S2 | S3 | Equal_Mean | 95% CI |
|---|---:|---:|---:|---:|---|
| Fold-0 | 2.91118 | 19.37424 | 15.46333 | **12.58291** | [12.30833, 12.86011] |
| Fold-1 | 3.21373 | 17.81502 | 15.81935 | **12.28270** | [11.95660, 12.62169] |

### Root cause (engineering)

- Soft grayscale probability maps create haze → inflate oriented contour energy `a_σ(x)` in the OCF **denominator**, crushing scores even when coarse shape exists (classic anti-aliased / blur trap; self-AA floor ≈70.8 vs crisp 100).
- Uncalibrated spatial logits degraded closed-set retrieval vs RankGauss prototypes (S2/S3 below exp03 despite some structure).
- Packaging path that loops live `ocf_cuda` over huge Top-M×N banks was aborted (throughput bottleneck); not a path to revive without bank-MBR / finalist-only exact OCF.

**Do not revive:** unconstrained STA→pixel Soft-IoU+BCE without crisp `{0,255}` projection / bank constraint.

## C. `exp05` Pop2Stroke + closed-set upgrades — lost every floor

Source: `runs/exp05_inductive/metrics.json`.

| Metric | exp05 2-fold | exp03 2-fold floor | Δ |
|---|---:|---:|---:|
| S1 | 19.56346 | 19.92522 | **-0.36176** |
| S2 | 22.51382 | 23.66594 | **-1.15212** |
| S3 | 17.37397 | 17.91860 | **-0.54463** |
| EM | 19.81708 | 20.50325 | **-0.68617** |

Fold-0 exp05 EM `20.64771`; Fold-1 EM `18.98646`.

Per-mouse Fold-0 modes show `S1_mode: "bank"` (Pop2Stroke path did not win open-set; bank fallback used). `submissions/exp05_inductive/README.md`: `Pop2Stroke-OCF collapsed (S1≈0); closed-set upgrades below floor on 2-fold mean`.

**Why no ship of exp05 heads:** task-decoupled Pareto selected `{"task1": "exp03", "task2": "exp03", "task3": "exp03"}` — all exp03.

**Do not revive:** Pop2Stroke open-set without a Fold gate that beats `S1>19.92522`; closed-set changes that regress S2/S3.

