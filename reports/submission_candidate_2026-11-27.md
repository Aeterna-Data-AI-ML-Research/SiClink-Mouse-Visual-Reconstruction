# Submission candidate (no upload) — 2026-11-27

`ALLOW_KAGGLE_SUBMIT=False`. One daily slot available; **do not submit** until you unlock this exact hash.

## Recommendation

| Field | Value |
|---|---|
| **File** | `submissions/exp16_rc5_sk_s2/kaggle_submission.zip` |
| **Full SHA256** | `a01c8923d7f6bf2c9ff15ab68722426f6eced47ef73bb95f0f8db92399907ff5` |
| **T1** | exp05 (= live exp10 T1), bit-exact |
| **T2** | fuse_rc5_a0.5 ∘ Sinkhorn τ=0.5 (D7-validated) |
| **T3** | exp05 (= live), bit-exact |
| **Already scored on LB?** | **No** (only exp10 `f9ecac63…` @ 24.32489 is verified) |
| **verify 14/14** | PASS |
| **Gate15+16** | PASS |
| **Conditional LB** | ≈ **25.33** if D7 ΔT2=+3.02 transfers (÷3); LOCAL_CV ≠ LB |

Evidence: `runs/d7_rc5sk_vs_exp10mt_s2_2fold/summary.json` (ΔT2 +3.02, z 14.54, all gates).  
Codex package review #5 (`01a21b4e-…`) — distinct from earlier “run D7” instruction.

## B3-on-live (not recommended today)

`745cb85a…`: 14/14 PASS; T2/T3 bit-exact vs exp10; T1 CV KEEP — but **Gate15 FAIL** (`task1/mice2` mean_OCF **31.07 < 35**). Combined B3+RC5+exp05 **not prepared for submit**. Do **not** add +1.01 to old ~29.4 B3 projection.

## Temporal research (parallel, $0)

Codex #6 (`01a21b51-…`): residual temporal CNN vs pooled-input control can answer within-window timing beyond early/late; compare add-on vs RC5∘SK; exp10 = scored incumbent.  
Local smoke **PASS** (`runs/d8_temporal_rcnn_smoke/summary.json`): 533k params equal arms, MPS ~8.5k samples/s, loss↓. **No GPU proposal** until MPS Fold-0 clears cloud gate (≥+0.5 OCF vs applicable CHAMPION entry).

## Staging policy note

Staging is **nonterminal**. 40+ remains the objective; this candidate is an intermediate LB step only.
