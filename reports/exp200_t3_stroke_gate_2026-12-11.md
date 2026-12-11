# EXP200: T3 learned gate promoting stroke-retriever glyphs from outside exp70's top 100 (2026-12-11)

**Verdict: FAIL on both folds; the gate is a no-op.** EXP192 stays the live stack. No package was built and nothing
was submitted.

**Spec (M):** "try a learned gate to promote glyphs the stroke-map retriever finds outside exp70's top 100. train on
inner held-out repeats, compare recall and exact OCF on both full folds".

## Setup

* **Scripts.** Candidates and features come from `scripts/run_exp199_t3_reranker_v2.py` (the shared T3 extraction
  pass, files `*_g200.npz`). The gate and evaluation are in `scripts/run_exp200_t3_stroke_gate.py`.
* **Stroke-map retriever = EXP188.** It is the oriented-stroke component likelihood: stroke-energy plus ink-density
  maps, ridge-mapped to per-session neural templates, scored by the query's Gaussian log-likelihood.
* **Candidates.** Per row, the stroke top-20 glyphs NOT in exp70's top 100. The top 100 is ranked by the shipped
  `revised` posterior.
* **16 gate features:**
  * stroke z, rank and gap;
  * exp70 top-1 probability and entropy;
  * the glyph's exp70 z and rank;
  * the exp69 base z;
  * the exp69 Retriever z and rank;
  * the EXP186 and EXP187 z;
  * OCF utility to exp70's top 5 (mean and max);
  * ink;
  * hub-ness.
* **Gate.** A HistGradientBoostingClassifier with target "the true glyph is this candidate".
* **Arms:**
  * `gate_alone`: swap in the best promoted glyph when its gate probability is above the threshold.
  * `gate_insert`: R[c] ← max(R[c], w · p · max R), then the shipped MBR.
* **Training and selection are inner-only:**
  * Each fold has 3 session blocks, where the query is held-out repeat 4.
  * For each block, the threshold or w is chosen by leave-one-session-out on the other two sessions only.
  * The gate is then refit on those two sessions and applied once to the block.
  * Fold 0 and fold 1 are both clean reads.
* The control equals the shipped exp70 decode on every block (asserted).

## Results (both full folds; 2,408 seen glyphs × 3 blocks per mouse)

| | f0 mice1 | f0 mice2 | f1 mice1 | f1 mice2 |
|---|---:|---:|---:|---:|
| exp70 OCF | 24.38 | 20.66 | 24.95 | 20.31 |
| exp70 top-1 recall (= exact-hit rate) | 5.80% | 2.28% | 6.40% | 2.17% |
| exp70 top-100 recall | 60.6% | 47.1% | 62.4% | 44.2% |
| Truth among stroke top-20 outside exp70's top 100 (ceiling) | 1.99% | 2.13% | 1.84% | 2.13% |
| gate_alone Δ OCF (rows changed) | +0.000 (0) | +0.000 (0) | +0.000 (0) | +0.000 (0) |
| gate_insert Δ OCF (rows changed) | +0.000 (0) | −0.001 (2) | −0.017 (3) | +0.001 (2) |
| gate_insert exact-hit rate | 5.80% | 2.28% | 6.38% | 2.17% |

* **Pooled Δ:** gate_alone 0.000 on both folds. gate_insert −0.001 (z −1.35) on f0 and −0.008 (z −1.40) on f1.
* **Rule 1 fails on both folds** → EXP192 stays locked.
* **Top-100 recall with promotion:**
  * With an oracle gate, top-100 recall rises by at most the ceiling row, about 2 points.
  * The learned gate never assigns a promoted glyph enough probability to change a decode. Inner-selected
    thresholds of 0.1–0.3 are never reached, and inserts at up to w = 4 flip at most 3 of 7,224 rows.

## Reading

* **The ceiling is tiny.** For 32–57% of rows the truth lies outside exp70's top 100. The stroke retriever's top 20
  catches only ~2% of all rows from that pool.
* **Within that pool the base rate is about 1 in 1,000 candidates.** That is ~2% of rows × 1 hit ÷ 20 candidates.
  The stroke term itself is weak: its top-1 is 0.8–2.3% and its top-100 is 28–40% (EXP188 diagnostics). Nothing in
  the features separates the rare true glyph from the 19 decoys. A calibrated gate correctly outputs p ≪ 0.1.
* **Even a perfect gate pays little.** It would move ~2% of rows from "truth absent" to "truth in a candidate set of
  ~120", not to "truth picked", so the exact-OCF upside is well under +0.1.
* **Stroke features are a dead end at this scale.** Recovering out-of-shortlist glyphs needs evidence that ranks the
  truth near the top on its own; the stroke likelihood does not.

**Artifacts:** `runs/exp200_t3_stroke_gate/REPORT.json`, `run.log`. Candidate cells are in
`runs/exp199_t3_reranker_v2/cells/f{0,1}/*_g200.npz`, which is gitignored.
