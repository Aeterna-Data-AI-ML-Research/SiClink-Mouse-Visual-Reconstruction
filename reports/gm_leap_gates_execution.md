# GM leap gates A→D — execution

Script: `scripts/run_gm_leap_gates.py`  
Artifacts: `runs/gm_leap_gates/`  
Submit: **locked** (`ALLOW_KAGGLE_SUBMIT=False`). No package.

| Gate | Verdict | Evidence |
|------|---------|----------|
| **A** L6 font hard | **KILL** | IoU-matched STHeiti → 3500 CJK; n=200 `mean_seen_match_ocf=14.22` (gate ≥70). mean IoU=0.331 |
| **B** FWD-V1⊕exp03 | **KILL** | Fold-0 Top-20 fell both slots: S2/mice1 `0.471→0.299`; S2/mice2 `0.309→0.197`. Fuse refused; OCF unchanged |
| **C** mice2 5ms tower | **KILL** | S3/mice2 Fold-0 Top-20 `0.148→0.140`. No rise → stop |
| **D** promote/package | **NO** | `n_kept=0`, `em_delta_est=+0.00`, `package_eligible=false` |

## Notes

- A recovers a weak unicode map under `.cache_tmp/glyph_unicode_font_matched.json` but font bank is **not** competition-glyph identity (OCF≪70) → L6 closed.
- B FWD col-std hurts ranking vs residual adapter; CV≡test fuse never engages.
- C finer 5ms counts add no Top-20 MI on mice2/S3.
- Public LB floor remains **22.63617**; champion EM **21.075**. No refit.
