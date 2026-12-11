# EXP198: T2 view-model seed ensemble through the live EXP192 pipeline (2026-12-11)

**Verdict: FAIL (z below gate).** The pre-registered arm s7 is positive in all 4 outer cells, pooled +0.128, but
z = 1.18 is below 1.5. The diagnostic s15 (more seeds) is *negative* (−0.128), which points to seed noise rather
than a real ensemble gain. The f2/f3 confirm was not run (it was conditional on a pass). EXP192 stays live. No
package was built and nothing was submitted.

## Setup

* **Script:** `scripts/run_exp198_t2_seed_ensemble.py`; runner `runs/exp198_t2_seed_ensemble/run.sh`. It runs on
  MPS in about 5 minutes per fold.
* **New evidence.** Extra seeds 5–14 of the EXP122 outer metric view nets (the T2_1 metric view, of which the shipped
  stack uses seeds 0–4).
  * The recipe is exactly EXP122: the same 3-day leave-one-day-out configs over s1..s3, the locked inner epoch E*
    and the same hyper-parameters. The held-out day is never used.
  * Parameters ≥ 300k (asserted). Every seed's loss decreased (for example 9.49 → 6.52).
  * Checkpoints are in `.cache_tmp/exp198_t2_seeds/f{0,1}/`.
* **Pipeline.** ZO = zrow(mean residual over the seed set), then the EXP122B fuse, EXP168 self-train, EXP182 LDA
  self-train, EXP192 window averaging over shifts −2..2, and the shipped Sinkhorn/MBR decode. Everything except the
  seed set is frozen.
* **Control.** Seeds 0–4. The k=0 ZO equals the cached ZO (asserted); per mouse the control equals the EXP192 outer
  report score (asserted).
* **Pre-registration (no selection, so there is no inner stage):**
  * Primary arm s7 = seeds 0–6.
  * Diagnostic s15 = seeds 0–14 (not gated).
  * Gate on f0+f1: pooled > 0, z ≥ 1.5, worst mouse ≥ −0.5, each fold > 0. Then confirm on f2/f3.

## Results (outer, Δ OCF vs EXP192 / exact-hit rate)

| Cell | ctrl (s5) | **s7 (primary)** | s15 (diagnostic) |
|---|---|---|---|
| f0 mice1 | 48.932 / 33.51% | **+0.046** / 33.39% | −0.240 / 33.14% |
| f0 mice2 | 34.345 / 17.19% | **+0.153** / 17.40% | −0.416 / 16.61% |
| f1 mice1 | 31.045 / 14.83% | **+0.073** / 14.91% | −0.057 / 14.70% |
| f1 mice2 | 37.899 / 21.47% | **+0.240** / 21.68% | +0.203 / 21.68% |
| Pooled f0+f1 (z) | | **+0.128 (1.18)** | −0.128 (−1.11) |
| Per fold | | f0 +0.099, f1 +0.156 | f0 −0.328, f1 +0.073 |

**Gate:** pooled > 0, each fold > 0 and worst cell +0.046 all hold; z = 1.18 < 1.5 → **FAIL**.

## Reading

* **The gain is not monotone in the seed count.** s7 is +0.13 and s15 is −0.13. If more seeds were better evidence,
  s15 should be at least as good as s7, since it averages away more seed noise.
* **The likely mechanism.** Averaging more nets shrinks the residual's idiosyncratic variance before `zrow`. That
  changes the effective weight of the metric view inside the EXP122B fuse, whose G1/G2 were tuned for the 5-seed
  average. The pipeline is sensitive to which seeds are drawn, not to the ensemble size.
* **The s7 result is most consistent with a lucky seed draw.** The spread between s7 and s15, about 0.25, matches
  the size of the effect.
* **Seed ensembling of the existing metric view is not new evidence for T2 and is closed.** A fair test would need
  the fuse weights re-tuned on inner data for each ensemble size. EXP122's inner metric view is a single-seed net,
  so that would need inner retraining as well.

**Artifacts:** `runs/exp198_t2_seed_ensemble/REPORT_f{0,1}.json`, `outer_f{0,1}.npz`, `GATE_f01.json`, `run.log`.
