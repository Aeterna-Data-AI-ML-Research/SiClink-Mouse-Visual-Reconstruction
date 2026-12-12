# EXP205: retrain the T2 metric nets on the new glyph views (fair test of EXP203 / EXP204), 2026-12-11

**Verdict: FAIL (rule 1).** The selected arm (blur2 + RF0.5) advances at inner on f1 only. Outer pooled −0.116, z
−0.69, worst cell −0.610. Every fixed arm is ≤ 0 pooled; the best, RF0.5, is +0.004 (z 0.04). EXP192 stays locked.
The f2/f3 confirm was not run (it was conditional on a pass). No package was built and nothing was submitted.

## Setup

* **Script and runtime.** `scripts/run_exp205_t2_retrain_views.py`; runner `runs/exp205_t2_retrain_views/run.sh`.
  It ran on MPS under the guard, about 28 minutes per fold, and trained 300 metric nets.
* **One shared glyph view per arm.** The same transformed glyphs build:
  * the image kernel, hence the KRR templates P = H·M seen by the metric net, the LDA view and both self-training
    steps (EXP168 Day, EXP182 LdaDay);
  * the metric net's own glyph input `ink` (the 16×16 glyph).
* **Retraining.** The metric nets are retrained with the exact EXP122 recipe:
  * hyper-parameters, the locked inner-LODO epoch E* (mice1 10, mice2 20), neighbour targets from the OCF utility,
    parameters ≥ 300k, and a decreasing loss (asserted);
  * 5 seeds;
  * both the inner nets (per validation day v, trained on the other two days) and the outer nets (3-day LODO over
    s1..s3). The held-out day is never used.
* **Arms:**
  * `blur2`: Gaussian σ 2 px (EXP204);
  * `rf50`: RF decodability map at floor 0.5, the EXP203 v2 corrected map, built per cell from that cell's source
    days only;
  * `blur2rf50`: both.
* **Outputs and controls.**
  * Outputs remain the crisp glyphs and the utility is unchanged; the pipeline is the full EXP192 one.
  * `ctrl` is the shipped EXP192, asserted equal per cell.
  * `crisp5` is the crisp glyph view with inner nets retrained on 5 seeds. It is the *matched* inner reference:
    the shipped inner metric view is the single-seed EXP122 inner net, so a 5-seed retrain gains at inner from the
    seed count alone. That is the inner/outer bias seen in EXP203/204. At outer, crisp5 is identical to shipped.
* **Protocol.** Inner maxmin selection vs crisp5, outer read on f0/f1 vs shipped, rule 1.
* **Control-parity bug, fixed before the reported run.** The first run computed the net's crisp `ink` from /255
  floats instead of uint8 pixels (float32 rounding only). That changed f0 outer mice2 by −0.109 OCF and tripped the
  control assert. The stale crisp5 inner nets were moved to
  `.cache_tmp/exp205_t2_retrain_views/_stale_crisp5_floatink_20261211/`, and the crashed log is
  `run_v1_crashed.log`.

## Results (Δ OCF)

Inner, mean over 3 days:

| | f0 mice1 | f0 mice2 | f1 mice1 | f1 mice2 |
|---|---:|---:|---:|---:|
| crisp5 vs shipped (seed-count effect alone) | +0.176 | +0.213 | +0.317 | +0.147 |
| blur2 vs crisp5 | +0.136 | −0.203 | +0.073 | +0.134 |
| rf50 vs crisp5 | +0.023 | −0.116 | +0.008 | −0.232 |
| **blur2rf50 vs crisp5** (selected on both folds) | +0.105 | −0.091 → no advance | +0.254 | +0.105 → advance |

Outer, one read, Δ vs shipped EXP192 / exact-hit rate:

| Arm | f0 mice1 (48.93 / 33.51%) | f0 mice2 (34.35 / 17.19%) | f1 mice1 (31.05 / 14.83%) | f1 mice2 (37.90 / 21.47%) | Pooled (z) |
|---|---|---|---|---|---:|
| blur2 | −0.335 / 33.06% | +0.055 / 17.28% | −0.265 / 14.37% | −0.144 / 21.35% | −0.172 (−1.09) |
| rf50 | −0.090 / 33.43% | −0.165 / 16.99% | +0.048 / 14.95% | +0.225 / 21.64% | +0.004 (0.04) |
| **blur2rf50 (selected)** | −0.027 / 33.39% | +0.166 / 17.40% | −0.610 / 14.04% | +0.007 / 21.30% | **−0.116 (−0.69)** |

**Rule 1:** pooled −0.116, z −0.69, worst −0.610; inner_ok false (f0); outer_ok false (f1) → **FAIL**.

Metric-net training loss, last epoch, mean over 5 seeds (lower = better fit to the neighbour-OCF targets):

| | f0 outer m1 / m2 | f1 outer m1 / m2 | inner mean f0 / f1 |
|---|---|---|---|
| crisp (shipped / crisp5) | 6.767 / 6.715 | 4.962 / 7.929 | 6.510 / 6.322 |
| blur2 | 6.726 / 6.720 | 4.954 / 7.882 | 6.473 / 6.296 |
| rf50 | 6.740 / 6.712 | 4.951 / 7.921 | 6.491 / 6.308 |
| blur2rf50 | 6.713 / 6.725 | 4.955 / 7.880 | 6.462 / 6.289 |

## Reading

* **Retraining fixes the inner/outer mismatch, but the effect is not there.** Once crisp5 is the matched inner
  reference, the new glyph views add only ±0.1–0.25 at inner, mixed across mice. At outer they are a coin flip
  around zero (−0.61 to +0.23 per cell).
* **The nets fit the softened views slightly better.** Training loss is about 0.5% lower with blur. The better fit
  does not turn into held-out OCF or exact hits: every arm's exact-hit rate stays within ±0.5 points of shipped.
* **The host-paradigm hints (acuity, RF coverage) are already captured.** The shipped rich glyph features include
  σ 4/6 coarse and oriented maps, and the measured RF decodability map is weak and flat (≤ 16% R²). There is
  little left to gain from reshaping the glyph view.
* **The pipeline itself is noisy at about 0.1 OCF.** The control-parity bug showed that a float32-rounding change in
  one input moves an outer cell by 0.11 OCF. Single-cell differences of that size are within the self-training
  pipeline's numerical noise, which the paired bootstrap z does not capture.
* **One side-read, not gated.** crisp5 shows that a 5-seed *inner* metric view is worth +0.15–0.32 at inner. That
  bears only on the inner protocol, not on what ships: the shipped outer view already uses 5 seeds.

**Artifacts:** `runs/exp205_t2_retrain_views/REPORT_f{0,1}.json` (per-cell scores, hits and losses),
`per_sample_f{0,1}.npz`, `GATE_f01.json`, `run.log`. Nets are in `.cache_tmp/exp205_t2_retrain_views/` (gitignored).
