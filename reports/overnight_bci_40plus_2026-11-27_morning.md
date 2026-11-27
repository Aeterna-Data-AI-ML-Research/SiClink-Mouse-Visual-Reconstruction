# Overnight morning report — 2026-11-27

**Decision: STAGED_LOCAL_CANDIDATE** (local CV only; no Kaggle submit)  
**Verified LB:** 24.32489 (unchanged)  
**ALLOW_KAGGLE_SUBMIT:** False  
**B3 LOCK:** `547a6bd4…` intact  
**Deadline:** 2026-11-27 06:00:37 +02 (respected)

## Candidate vs incumbent

| Role | Identity |
|---|---|
| **Incumbent** | `exp10_mt_s2_sinkhorn` (`f9ecac63…`) — verified LB 24.32489 |
| **Staged candidate** | S2-only swap → `fuse_rc5_a0.5 ∘ Sinkhorn τ=0.5` (`a01c8923…` existing package) |
| **T1** | Unchanged in this candidate (B3 LOCK preserved separately) |
| **T3** | Unchanged |

Stage record: `runs/overnight_bci_40plus_2026-11-26/STAGED_LOCAL_CANDIDATE.json`

## Official OCF (LOCAL_CV Val-S2) — D7 confirmation vs fold-faithful exp10-MT∘SK

| fold/mouse | exp10-MT∘SK | rc5∘SK | Δ OCF | z |
|---|---|---|---|---|
| f0/mice1 | 29.89 | 34.72 | **+4.825** | 10.54 |
| f0/mice2 | 23.63 | 26.25 | **+2.620** | 6.39 |
| f1/mice1 | 22.79 | 24.90 | **+2.105** | 5.39 |
| f1/mice2 | 25.06 | 27.59 | **+2.528** | 5.55 |

- **ΔT2 (pooled mean):** +3.020  
- **Equal-task proj (ΔT2/3):** **+1.007**  
- **Pooled z:** 14.54  
- **R@20:** not computed in D7 (OCF primary; diagnostic deferred)

Artifact: `runs/d7_rc5sk_vs_exp10mt_s2_2fold/summary.json`

## Gates

| Gate | Result |
|---|---|
| ΔT2 ≥ +0.30 | PASS |
| ΔEM proj ≥ +0.10 | PASS |
| z ≥ 2.5 | PASS |
| Per-fold ΔT2 > 0 | PASS |
| No mouse regression | PASS |
| ALLOW still False | PASS |
| Locks untouched | PASS |
| No submit / no cloud | PASS |

## Validation protocol / selection limitations

- Protocol: Val-S2 held-session, n=2408/mouse/fold, PNG-parity OCF, same bank/renderer.  
- D7 = confirmation against **locked exp10 multitrial∘SK** on both folds.  
- Prior exp16 KEEP was vs weaker `sinkhorn_only` comparator — treat that as selection evidence; D7 is the incumbent-matched confirmation.  
- Does **not** change verified LB until an authorized submit.

## Codex exchanges (actual)

| # | Thread | Decision |
|---|---|---|
| 01 | `01a21972-7115-7132-9448-4a979613795c` | A→C→B + diag vs LW |
| 02 results | `01a219cb-ce40-74c2-b8e5-f9d2cd9cb70e` | HOLD C; corrected timing |
| 03 | `01a219ed-25ef-7ec3-a344-223cdbe327cd` | Close timing; S3 conf-fusion |
| 04 | `01a21a44-b6d0-7a03-bbd3-7c4a4b87adab` | Close D6; rc5∘SK vs exp10-MT |

## Closed / failed (excluded from promo)

- A MAP, A2 LW≈diag, B session-residual (mice2−)  
- C early‖late (capacity bug; selection-only)  
- Corrected timing F1 (mice1 paired lb95 vs base ≤0)  
- D6 S3 conf-weighted fusion (ΔS3=−0.019)

## S3 protocol audit

Val-S3 in `build_fold_protocol` is already within-session hold-one-repeat (task-matched). Documented in `runs/overnight_bci_40plus_2026-11-26/s3_protocol_audit.md`.

## Next (human)

- Unlock only if authorizing submit of S2-spliced package.  
- Optional: add R@20 diagnostic on D7 rows; B3 T1 splice remains a separate HOLD pending live-matched audit.
