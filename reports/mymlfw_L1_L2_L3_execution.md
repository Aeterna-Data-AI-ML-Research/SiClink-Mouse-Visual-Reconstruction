# mymlfw L1 → L2 → L3/L5 execution report

**Date:** 2026-11-24  
**Script:** `scripts/run_mymlfw_L1_L2_L3.py`  
**Artifacts:** `runs/mymlfw_L1_L2_L3/`  
**Submit:** `ALLOW_KAGGLE_SUBMIT=False` (no package / no upload)  
**Cloud:** $0 · full-fold n asserted (S1=340, S2=2408, S3=7224 per mouse/fold)

## Verdict

**NO_PROMOTE.** No lever cleared slot gates (`Δ≥+0.15`, `z≥2.2`) and overall EM gate (`Δ≥+0.30`, `z≥2.5`). Keep `exp09_s3_hybrid` / public LB **22.63617**. Queue **L6** (open-set S1 crisp font bank).

Anti-blur held: all decode via hybrid Exact-OCF bank → crisp `((pic≥128)*255)`; **no pixel averaging**.

## L1 — S3/mice2 (P0) — FAIL

| Arm | fold0 | fold1 | mean | Δ vs 17.919 | z | Pass |
|---|---:|---:|---:|---:|---:|:---:|
| L1a exp03 + τ/β + hybrid MBR | 17.785 | 17.295 | **17.540** | −0.379 | −1.09 | No |
| L1b + dPCA(pcs=4) + R_in shrink α=0.667 | 17.536 | 16.953 | **17.244** | −0.674 | −1.63 | No |

Ledger: `L1_s3_mice2_hybrid_exact` → **kill** (keep exp05 floor on S3/mice2).

## L2 — logit/posterior blend (P0) — no safe splice

Towers A (exp03) + B (dPCA+session). Tower C Forward-V1 skipped (`INCLUDE_FWD_V1` off; MPS too slow).

| Slot | 2-fold mean | vs champ slot | Keep? |
|---|---:|---:|:---:|
| S2/mice1 | 25.271 | +1.055 | No — fold gap 27.71 vs 22.83 → z≈0.30 |
| S2/mice2 | 22.817 | −1.399 | No |
| S3/mice1 | 19.752 | −0.055 | No |
| S3/mice2 | 17.541 | −0.377 | No |

Simplex always included pure `w_A=1` so blend could not force a regression below Tower A on a given fold — but **mean** still missed gates.

## L3+L5 — S2 τ/CSLS + mice2 stability — FAIL

| Slot | mean | Δ | z | Pass |
|---|---:|---:|---:|:---:|
| S2/mice1 | 25.124 | +0.907 | 0.25 | No (fold instability) |
| S2/mice2 + stability | 21.780 | −2.437 | −8.98 | No |

## Scoreboard (strict gates → champion unchanged)

| Metric | Value |
|---|---:|
| S1 | 20.145 |
| S2 | 24.217 |
| S3 | 18.863 |
| 2-fold EM | **21.075** |
| Δ vs champ | **0.000** |
| Est. LB | ~23.21 (unchanged) |
| SHA / package | none |

## mymlfw ledger

- Killed: L1 S3/mice2, L3 S2 τ path (fold-z fail / mice2 regress)  
- Open remains: L2 (needs stabler folds / Tower C), L5 session5-specific, **L6** S1 open-set  

## Next

1. **Do not submit** today on these CV results.  
2. **L6** open-set S1 crisp font-matched bank (queued).  
3. Optional: `INCLUDE_FWD_V1=1` overnight for Tower C on S2 only after CPU hogs cleared.  
4. Revisit S3/mice2 only with a new inductive feature (not another τ/dPCA retune of the same tower).
