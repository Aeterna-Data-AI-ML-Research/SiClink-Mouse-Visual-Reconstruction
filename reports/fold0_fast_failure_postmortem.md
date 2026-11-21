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

## Fix direction (`exp00_v2`)

1. Compact float32 features (10 ms @ 20–220 ms + 50 ms coarse) + **per-(mouse,session) block-own** z-score  
2. PCA → Ledoit–Wolf whitened centroids; score **pure Top-1 `{0,255}`** for S2/S3 (no M1 drag)  
3. S1: compare M1 ridge vs seen-prototype kNN separately  
4. `/tmp` official read cache + `caffeinate -dimsu` to survive disk sleep
