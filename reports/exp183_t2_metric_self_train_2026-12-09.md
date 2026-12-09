# EXP183: T2 metric-net self-training on target-day pseudo-labels (2026-12-09) — KILL (inner, fold 0)

Tag: TRANSDUCTIVE. Script `scripts/run_exp183_t2_metric_self_train.py`. Mac MPS, one guarded job, 6.9 min, lowest free RAM 32 %. The 6 retrained inner nets reproduced the cached EXP122 inner Z (mean row corr 0.9998).

Fine-tune copies of the source-trained EXP122 metric net on (target-day query, pseudo glyph) pairs with core_step, cross-fitted halves, then add α·Z_st on top of live EXP168. Grid ρ {0.4, 0.6} × epochs {2, 6} × α {0.1, 0.25, 0.5}; selection by worst-mouse inner gain.

| | mice1 | mice2 | mean |
|---|---:|---:|---:|
| best ctrl (source Z, α 0.1) | −0.072 | −0.061 | −0.067 |
| best st (ρ0.6, ep6, α0.1) | +0.161 | −0.156 | +0.002 |
| oracle (ρ0.6, ep6, α0.5) | +1.557 | +0.271 | +0.914 |

Selected arm is a control (−0.067) → KILL_INNER_NO_ADVANCE; fold 1 not run.

Reading: an extra metric-net term on top of EXP168 already costs a little; self-training helps mice1 only and hurts mice2 everywhere; the oracle ceiling (+0.9) is a third of EXP182's (+2.9). The metric-net term has little left.
