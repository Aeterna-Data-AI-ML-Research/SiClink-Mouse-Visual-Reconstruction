# EXP197: learned T2 top-K reranker on top of the live EXP192 stack (2026-12-11)

**Verdict: KILL_INNER.** A learned reranker over the EXP192 top-K does not beat the shipped Sinkhorn/MBR decode.
Every arm is negative on the inner leave-one-day-out cells of both folds. The protocol-selected arm loses on fold 1
outer (−0.607, z −2.81). EXP192 stays live. Local only: no package was built and nothing was submitted.

## Setup

* **Script:** `scripts/run_exp197_t2_topk_reranker.py` (stage EXTRACT, MPS) + `scripts/exp197_rank.py` (stage RANK, CPU).
* **Runtime:** about 5 minutes of extraction per fold and 10 minutes of ranking, under `runs/_guard/guard.sh`.
* **Cells.** Per fold there are 6 INNER cells (mouse × source day, EXP121 inner models) and 2 OUTER cells (mouse ×
  held-out day). Each cell rebuilds the live EXP192 logits: the EXP182 final logits averaged over shifts −2..2.
  * Asserts: k=0 views equal the cached features, and every cell's control equals the EXP192 report score.
  * The outer hit rates (33.51 / 17.19 / 14.83 / 21.47%) equal EXP192's.
* **Candidates.** Top-50 per row by shipped expected utility E = posterior(L192, τ) @ Uᵀ.
* **26 features per (row, candidate):**
  * E, its gap and rank;
  * the EXP192 log-posterior, z-score and rank;
  * the EXP182 logit at each of the 5 shifts;
  * the k=0 components: base, metric view, LDA view, fused L_ship, EXP168 live;
  * top-1 / top-5 agreement over those 10 views;
  * Sinkhorn column mass and hub-ness;
  * mean OCF utility to the other 49 candidates;
  * ink mass;
  * margin to the row's best.
* **Ranker.** sklearn `HistGradientBoostingClassifier`, pointwise, target = true glyph. lightgbm is not installed.
* **Arms:**
  * `rr_K50_argmax`;
  * `rr_K{20,50}_mbr`: softmax of the ranker logit over the top-K, then MBR over all glyphs;
  * `rr_K{20,50}_a{α}`: L192 + α · median row std · z(ranker) on the top-K, then the shipped decode.
* **Protocol.**
  * Inner: leave one source day out (train on the other two days, both mice), with maxmin selection.
  * Outer: train on all 6 inner cells, read once.
  * Rule 1 pooled over folds 0 and 1.

## Inner (leave-one-day-out, mean gain vs EXP192 over 3 days × 2 mice)

| Arm | f0 | f1 |
|---|---:|---:|
| rr_K50_argmax | −0.268 | −0.657 |
| **rr_K20_mbr** (selected on both folds) | **−0.033** | **−0.227** |
| rr_K50_mbr | −0.120 | −0.219 |
| rr_K20_a0.25 / 0.5 / 1 / 2 | −0.575 / −1.154 / −1.326 / −1.395 | −0.674 / −1.121 / −1.291 / −1.604 |
| rr_K50_a0.25 / 0.5 / 1 / 2 | −0.605 / −0.909 / −1.069 / −1.097 | −0.583 / −0.792 / −1.013 / −1.320 |

No arm advances on either fold (pooled > 0 and both mice ≥ 0 is never met).

## Outer (one read, Δ OCF vs EXP192 / exact-hit rate)

| Arm | f0 mice1 (ctrl 48.93, 33.51%) | f0 mice2 (34.35, 17.19%) | f1 mice1 (31.05, 14.83%) | f1 mice2 (37.90, 21.47%) | Pooled Δ (z) |
|---|---|---|---|---|---:|
| rr_K50_argmax | +0.61 / 35.17% | −0.44 / 17.82% | −0.70 / 14.49% | −0.80 / 21.68% | −0.33 (−1.75) |
| **rr_K20_mbr (selected)** | +0.37 / 34.39% | −0.16 / 17.44% | −0.67 / 13.95% | −0.55 / 21.10% | −0.25 (−1.51) |
| rr_K50_mbr | +0.59 / 34.59% | −0.11 / 17.36% | −0.71 / 13.79% | −0.68 / 20.76% | −0.23 (−1.41) |
| rr_K50_a0.25 | +1.36 / 36.50% | −0.54 / 18.06% | −0.95 / 14.33% | −0.11 / 22.76% | −0.06 (−0.27) |
| rr_K20_a0.25 | +0.98 / 36.05% | −0.54 / 17.82% | −1.00 / 14.29% | −0.81 / 21.68% | −0.34 (−1.62) |
| larger α (0.5–2) | down to −0.67 | down to −1.83 | down to −1.40 | down to −1.92 | −0.47 to −1.46 |

**Rule 1 (selected arm per fold, pooled):** Δ −0.251, z −1.55, worst mouse −0.667, inner and outer both negative → **FAIL**.

## Recall diagnostics (outer, by shipped E)

| Cell | Top-1 (hit) | @5 | @20 | @50 |
|---|---:|---:|---:|---:|
| f0 mice1 | 33.5% | 52.9% | 67.4% | 77.1% |
| f0 mice2 | 17.2% | 33.1% | 47.8% | 58.5% |
| f1 mice1 | 14.8% | 27.9% | 41.6% | 52.4% |
| f1 mice2 | 21.5% | 40.7% | 55.2% | 65.9% |

## Reading

* The headroom is real: the truth is in the top 20 for 42–67% of rows but picked for 15–34%. The features available,
  though, are all transformations of the same views that the shipped decode already combines. The reranker learns
  mostly "trust E", plus day-specific quirks that do not transfer.
* **The arms trade OCF for exact hits.** Several arms raise the exact-hit rate (f0 mice1 33.5 → 36.5%,
  f1 mice2 21.5 → 22.8%) and still lose OCF. The MBR decode deliberately picks "safe" glyphs with high expected
  utility. A ranker trained on the identity target ignores the partial credit OCF gives to near misses.
* **There is a domain shift between inner and outer cells.** Inner cells use the EXP121 inner models (two source
  days), outer cells the three-day models. f0 mice1 outer gains (+0.4 to +1.4) did not show up in inner, and the f1
  outer losses did. Neither direction is predictable from inner.
* To move T2 further, the next lever has to be **new evidence**, not a recombination: a better view model
  (EXP198 seed ensemble) or a different neural representation. A reranker on the existing views is closed.

**Artifacts:**
* `runs/exp197_t2_topk_reranker/REPORT_rank_f01.json`
* `outer_per_sample_f01.npz`
* `cells/f{0,1}/` (features; L192 per cell). The cells are gitignored.
