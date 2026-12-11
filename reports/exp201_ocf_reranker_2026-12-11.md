# EXP201: OCF-target top-K reranker for T2 (2026-12-11)

**Verdict: FAIL (rule 1).** Fold 1 does not advance at inner, and both folds are negative at outer. Pooled over the
outer reads: −0.150, z −1.50. The T3 variant was not run, because it was conditional on T2 passing. EXP192 stays
live. No package was built and nothing was submitted.

## Setup

* **Script:** `scripts/run_exp201_ocf_reranker.py` (`TASK=t2`; `TASK=t3` is implemented but was not run).
* **Inputs.** It reuses the EXP197 cells (26 features, top 50 by shipped expected utility E) and runs on CPU in
  2.1 minutes.
* **Target.** Regress the OCF the row would earn if candidate c were output, target(r, c) = U[c, truth_r], with U
  the official OCF utility matrix indexed [pred, truth]. The target is not identity.
* **Model.** `HistGradientBoostingRegressor` (squared error), trained on training days only.
* **Arms:**
  * `ocf_argmax`: argmax of predicted OCF over the top 50.
  * `fused_a{α}`: α·pred + (1−α)·E for α in 0.25, 0.5, 0.75. E is on the same OCF scale as the target.
* **Protocol.** As EXP197: inner leave one source day out, maxmin selection; outer trained on all 6 inner cells and
  read once; rule 1 pooled over f0 and f1.

## Results

Inner gain vs EXP192 (mean over 3 days × 2 mice):

| Arm | f0 | f1 |
|---|---:|---:|
| ocf_argmax | −0.310 | −0.591 |
| **fused_a0.25** (selected on both folds) | **+0.055** (m1 +0.061, m2 +0.049) → advance | **+0.017** (m1 −0.025, m2 +0.059) → no advance |
| fused_a0.5 | +0.053 | −0.100 |
| fused_a0.75 | −0.174 | −0.263 |

Outer, one read: Δ OCF vs EXP192 / exact-hit rate. The ceiling column is the mean OCF of the best candidate in the
top 50 (an oracle).

| Cell | ctrl | top-50 OCF ceiling | ocf_argmax | fused_a0.25 (selected) | fused_a0.5 | fused_a0.75 |
|---|---|---:|---|---|---|---|
| f0 mice1 | 48.93 / 33.51% | 84.00 | −1.17 / 31.81% | −0.27 / 33.10% | −0.42 / 32.89% | −0.83 / 32.31% |
| f0 mice2 | 34.35 / 17.19% | 71.04 | −0.56 / 16.45% | −0.25 / 16.86% | −0.56 / 16.49% | −0.44 / 16.65% |
| f1 mice1 | 31.05 / 14.83% | 66.13 | −0.55 / 13.83% | −0.11 / 14.53% | −0.20 / 14.41% | −0.38 / 14.12% |
| f1 mice2 | 37.90 / 21.47% | 76.17 | −1.24 / 19.10% | +0.04 / 21.39% | −0.37 / 20.85% | −0.63 / 20.35% |

| | f0 | f1 | Pooled (z) |
|---|---:|---:|---:|
| Selected arm (fused_a0.25) | −0.264 (z −1.48) | −0.037 (z −0.38) | −0.150 (−1.50) |
| Fixed-arm pooled: ocf_argmax / a0.25 / a0.5 / a0.75 | | | −0.88 (−5.1) / −0.15 (−1.5) / −0.39 (−3.1) / −0.57 (−3.7) |

**Rule 1:** pooled < 0, inner_ok is false (f1 mice1 is negative at inner), and outer_ok is false → **FAIL**.

## Reading

* **Retargeting to OCF removes the trade-off seen in EXP197/199, where exact hits rose while OCF fell, but it does
  not add signal.** Every arm now loses both exact hits and OCF. The more weight the model gets, the worse it does,
  which is the signature of learning nothing beyond E.
* **Expected utility E is already the Bayes-optimal OCF choice under the calibrated EXP192 posterior.** A regressor
  that only sees transformations of that posterior and its views cannot beat it; it only adds estimation noise.
  The small positive inner signal at α = 0.25 did not transfer to outer.
* **The headroom is large but needs information, not decoding.** The top-50 OCF ceiling is 66–84, against a
  control of 31–49.
* EXP197, EXP199, EXP200 and EXP201 together close reranking or decoding on the existing T2/T3 evidence. The
  remaining T2 lever is new evidence (EXP198 seed ensemble, running).

**Artifacts:** `runs/exp201_ocf_reranker_t2/REPORT_f01.json`, `run.log`.
