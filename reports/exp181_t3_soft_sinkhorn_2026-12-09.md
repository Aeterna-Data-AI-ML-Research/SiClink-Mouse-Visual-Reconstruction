# EXP181: Task-3 soft Sinkhorn posterior before per-row MBR (2026-12-09) — KILL

Decode-only on cached exp70 `revised` (control asserted = shipped exp70). Full 7,224 rows per mouse. Selection on fold 0, one read on fold 1. Mac, one guarded job, lowest free RAM 32 %. Script `scripts/run_exp181_t3_soft_sinkhorn.py`.

Fold 0 (control 24.380 / 20.659, both 22.520):

| Arm | mice1 | mice2 |
|---|---:|---:|
| S1 (τ 1) i1 / i3 / i30 | 24.414 / 24.433 / 24.419 | 20.679 / 20.694 / 20.684 |
| S0.75 | ~24.10–24.18 | ~20.34–20.40 |
| S1.5 / S2 / S3 | ~22.85 / ~21.0 / ~19.2 | ~20.15 / ~19.6 / ~18.6 |
| geometric mix τ1 l .25 / .5 | 24.388 / 24.363 | 20.733 / 20.707 |

Selected S1_i3: f0 Δ +0.044 (z 1.13, CI [−0.03, +0.12]). Fold-1 read: Δ −0.081 (z −2.09); mice1 −0.119, mice2 −0.043. **KILL.**

Reading: together with EXP166 (sharpened Sinkhorn / Hungarian) the one-glyph-per-block constraint adds nothing usable to the T3 posterior, and with EXP180 (non-bank outputs) the T3 decode/output side is closed.
