# Forward + open-set climber — final

**Finished:** 2026-11-25 07:40 · Mac MPS · `ALLOW_KAGGLE_SUBMIT=False`  
**Verdict:** **HOLD** — EMΔ ≈ **+0.0845** &lt; +0.30 (zero S2/S3 twin regressions)

## SUBMIT_MAX_LOCAL gate

| Check | Result |
|---|---|
| EM Δ ≥ +0.30 | Fail (+0.0845) |
| Zero S2/S3 regressions | Pass |
| Package / submit | **HOLD** / locked |

## Exact-OCF Top-M MBR (F3) kept slots

| Slot | exactΔsoft | champΔ | verdict |
|---|---:|---:|---|
| S1/mice1 | +0.514 | +1.252 | KEEP |
| S2/mice1 | +0.589 | +0.436 | KEEP |
| S3/mice1 | +0.256 | +0.109 | KEEP |
| S2/mice2 | +0.699 | −1.290 | KEEP (twin) |
| S1/mice2 | −0.142 | −1.695 | KILL |
| S3/mice2 | +0.119 | −0.200 | KILL |

Task champΔ (KEEP-averaged): S1 **+0.63**, S2 **−0.43**, S3 **+0.05** → EM **+0.08**

## Notes

- S3 used `S3_BASE_ONLY` (no H6 fuse) after macOS SIGKILL on mice2/S3; mice1/S3 fuse had already shown Δ≈0.
- H8 STA blend logged on mice2/S1 f0 (`w=(0.7,0.2,0.1)`, h8=True) — attribution baseline for later Stroke-AE.
- Artifacts: `runs/forward_openset_climber/{F12_gates,F3_exact_mbr_gates,promote,summary}.json` + `ckpt/` (12/12)

## Next (parked until operator go)

1. Stroke-AE / glyph-manifold open-set S1 (H8 STA prior/fallback)
2. Slice-conditioned τ + length-prior calib (nested CV)
