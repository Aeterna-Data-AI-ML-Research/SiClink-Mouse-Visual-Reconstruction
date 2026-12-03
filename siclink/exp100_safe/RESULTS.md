# EXP100 safe-floor results

The local CPU fallback passed all 14 archive checks. Hold the package for review. Task 2 mouse 2 produced 1,671 distinct glyphs against the requested floor of 1,800. Its shipped baseline used 1,619.

## Package comparison with exp85 (public LB 46.94093)

| Task | Rows | Changed | Unique shipped | Unique fallback | Mean OCF vs shipped |
|---|---:|---:|---:|---:|---:|
| task1 | 2,720 | 376 | 340 | 340 | 90.011 |
| task2 | 5,496 | 1,346 | 2,378 | 2,427 | 81.663 |
| task3 | 21,984 | 0 | 2,205 | 2,205 | 100.000 |

Local archive SHA256 `47bb9e10b94862c266969282b972cf879f3231372a9940d89b2f04b9f7724f73`. All 21,984 Task 3 PNGs and manifest rows matched exp85. The upload lock remained active.

## Task 1 confidence-gated cross-session pooling

Each held-out fold used settings selected on the opposite fold. All deltas are exact OCF points relative to the locked mouse temperatures of 0.16 and 0.12.

| Regime | Held-out fold | Delta | Grouped z | Mismatched-glyph delta |
|---|---|---:|---:|---:|
| R4 | f4 | +0.313 | 1.26 | -0.028 |
| R4 | f5 | -0.226 | -0.67 | -0.545 |
| A_R8 | f4 | +0.439 | 1.82 | -0.559 |
| A_R8 | f5 | +0.260 | 1.05 | -0.579 |

Neither regime cleared the two-fold promotion gate. The fallback uses the locked Task 1 decoder.
