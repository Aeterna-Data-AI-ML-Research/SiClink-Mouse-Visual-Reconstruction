# Unattended DS climber — live status

**Started:** 2026-11-24 21:34 · Mac MPS · `ALLOW_KAGGLE_SUBMIT=False`  
**Script:** `scripts/run_unattended_ds_climber.py`  
**Logs:** `runs/unattended_ds_climber/`  
**Gemini:** consult posted in Mac Gemini app (“SiClink BCI GM consult…”); waiting on Notebook connect / Answer-now.

## Aspiration vs honesty

| Target | Realistic tonight? |
|---|---|
| **40+ LB** | No without forward-encoder + open-set S1 leap (war-room 35+ path) |
| **~25–28 LB** | Possible if multiple champ-abs KEEPs stack |
| **Tomorrow submit** | Package only if EM path Δ≥+0.30; human unlock required |

## Live results

### E1 S3/mice2 session-align + soft-CE — **KILL**
- Fold-0: base 17.815 → cand **17.197** (Δfloor **−0.72**)
- Session RankGauss + soft-CE **hurt** mice2/S3 — do not reopen this combo.

### E2 soft-CE epochs=12 vs champ abs — **DONE / all slot KILL (twin gate)**
| Slot | Fold0 cand | Fold1 cand | champΔ≈ | twin gate |
|---|---:|---:|---:|---|
| S1/mice1 | 20.256 | 21.530 | **+0.75** | KILL (twin z&lt;0) |
| S2/mice1 | 26.764 | 22.216 | **+0.27** | KILL (twin≈0) |
| others | — | — | &lt;0 Fold0 | KILL early |

Note: S1/mice1 **beats champ abs** on both folds but failed twin paired-z (soft-CE ≤ hard-CE). Follow-up: gate cand **directly vs frozen H1 OCF vectors**, not vs twin.

### E3 S2/mice2 session-align — **RUNNING** (after E2)

## Tomorrow checklist (pre-staged)
- `runs/unattended_ds_climber/tomorrow_submit_checklist.json` written at end of run
- Upload only `kaggle_submission.zip` after unlock
- Never PNG zip; local OCF first

## Ops
```bash
tail -f runs/unattended_ds_climber/run.log
cat runs/unattended_ds_climber/status.json
# PID under caffeinate (started ~21:34)
```
