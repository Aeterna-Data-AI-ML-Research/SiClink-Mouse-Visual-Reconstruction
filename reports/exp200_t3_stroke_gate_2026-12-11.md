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

## Rerun with the stroke-map MLP retriever (`scripts/run_t3_stroke_map.py`), top 50 outside exp70's top 100

* **Retriever.** The run uses the spike-to-stroke-map MLP: one network per fold and mouse, trained on all 3 sessions
  × repeats 1–3, so repeat 4 is held out. Its saved checkpoints are in `runs/t3_stroke_map/`. Its posterior is the
  cosine retrieval over the 2,408 glyphs.
* This retriever is the likelier reading of "stroke-map retriever". Its own report: it recovers 13–15% of the truths
  outside exp70's top 100 (top-100 recall 27–37%), against ~4% for EXP188.
* **Candidates.** Its top 50 per row that are not in exp70's top 100 (`G_SRC=smap M200=50`, files `*_gmap50.npz`).
* **Features and protocol.** Same as above; the EXP188 z replaces the EXP187 z in the feature list.
* **Outputs.** `runs/exp200_t3_stroke_gate/gmap50/REPORT.json` and `runs/exp200_t3_stroke_gate/smap.log`.

| | f0 mice1 | f0 mice2 | f1 mice1 | f1 mice2 |
|---|---:|---:|---:|---:|
| Ceiling: truth in stroke-map top 50 outside exp70's top 100 | 4.21% | 5.22% | 4.43% | 5.23% |
| exp70 top-100 recall → after gate_insert | 60.63 → 60.63% | 47.12 → 47.12% | 62.38 → 62.42% | 44.16 → 44.17% |
| gate_alone Δ OCF (rows changed) | 0.000 (0) | 0.000 (0) | 0.000 (0) | 0.000 (0) |
| gate_insert Δ OCF (rows changed) | +0.002 (2) | −0.000 (1) | −0.010 (2) | −0.000 (1) |
| exact-hit rate (ctrl → gate_insert) | 5.80 → 5.80% | 2.28 → 2.28% | 6.40 → 6.38% | 2.17 → 2.17% |

* **Pooled:** gate_insert +0.001 (z 0.88) on f0 and −0.005 (z −1.10) on f1; gate_alone is 0. **FAIL on both folds.**
* **The ceiling doubles to ~4–5% of rows, but within the pool the truth is still ~1 in 1,000 candidates.**
  That is ~5% of rows × 1 hit ÷ 50 candidates. The gate's best probability stays below every inner-chosen
  threshold of 0.2–0.5.
* **Even an oracle that inserts all 50 promoted glyphs** would raise top-100 recall by at most 4–5 points and would
  leave the MBR decode almost unchanged. Those glyphs would enter a 150-candidate pool with low posterior mass.
* The stroke-map retriever is a better recall source than EXP188, but promoting it needs a signal that ranks the
  truth near the top among its out-of-shortlist candidates, and neither retriever provides one.
