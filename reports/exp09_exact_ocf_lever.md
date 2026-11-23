# exp09 lever: hybrid Exact-OCF MBR (S3 mice1)

## Best-practice choice

Decode closed-set MBR against the **hybrid Exact-OCF** glyph similarity matrix
(`.cache_tmp/hybrid_exact_ocf_2748.npz`) instead of soft-IoU — align the bank
metric with the host score. Inductive only; full Val-S3 (n=7224/mouse); no TD.

Falsified first (full-fold): H4 dPCA S3, H5 Huber S2, H2 session-shrink (task mean).

## CV gate (full fold)

| | Value |
|---|---:|
| S3 2-fold EM | **18.636** |
| vs floor 17.919 | **Δ=+0.717** |
| z | **6.85** |
| AGENTS refit gate | **PASS** |
| mice1 splice | PASS (19.81, Δ=+1.89) |
| mice2 splice | FAIL (17.46) → keep exp03 |

## Package

`submissions/exp09_s3_hybrid/` — SHA `3360f0bd…` · **14/14 PASS**
- S1/S2: champion H1 Exact-OCF MBR
- S3 mice1: hybrid Exact-OCF soft-MBR refit
- S3 mice2: champion/exp03 floor
- ink mean 0.181 · task3 unique 4450

`ALLOW_KAGGLE_SUBMIT=False`. Next unlock should prefer this over exp08 / plain exp09.
