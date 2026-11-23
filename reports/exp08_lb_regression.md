# exp08 LB regression report

**Verdict:** Not a submit/format failure. Modeling decode regression: **20.86957** vs prior **22.63617** (Δ **−1.77**).

| | Prior | Today |
|---|---|---|
| Package | `exp05_inductive` (exp03 floor / champion line) | `exp08_transductive` fuse |
| Kaggle ref | 58677524 | **58738999** |
| publicScore | **22.63617** | **20.86957** |
| Local CV EM | ~20.5 floor | claimed IND 25.56 / TD **26.19** |

## Why score went down

1. **Wrong recipe vs LB champion** — Uploaded fused full-bank exp03 ⊕ centered FWD-v2 ⊕ S3 R_in=4 + square Sinkhorn, not the inductive champion zip that scored 22.64.
2. **CV optimism** — TD CV 26.19 → LB 20.87 (−5.3). Fold TD (esp. mice1 S2) overfits gallery structure.
3. **Uniqueness ≠ accuracy** — TD task2 unique 2687 vs exp05 1715; distinct wrong glyphs still score poorly on OCF.
4. **Ink too thin** — mean ink 0.165 (exp08 TD) vs 0.203 (exp05) vs train ≈0.195; hurts contour overlap.
5. **FWD residual weight** — hub-collapse was fixed for gates, but 5–30% FWD mass still moved PNGs off the prior optimum.

Format gates **14/14 PASS** — packaging was fine; quality was not.

## Next submit rule

Stay on champion IND (or a proven IND delta with ink≈0.19–0.20 and per-task OCF ≥ prior slice). Treat CV TD ≫ LB and uniqueness↑+ink↓ as a red flag.
