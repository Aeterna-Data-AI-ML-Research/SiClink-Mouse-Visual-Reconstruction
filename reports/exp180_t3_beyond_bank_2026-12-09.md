# EXP180: Task-3 beyond-bank Bayes output (2026-12-09) — KILL

Question: with diffuse T3 posteriors (median max-p ≈ 0.045), does a crisp non-bank image built from the exp70 `revised` posterior beat the shipped per-row MBR bank glyph on actual OCF?

Run: Mac, one job under the mac_guard copy (nice, 3 workers), folds 0 and 1, 900 random rows per (fold, mouse), PNG-parity OCF vs truth. Control (MBR) asserted equal to shipped exp70 predictions and scores. Lowest free RAM 33 %. Script `scripts/run_exp180_t3_beyond_bank.py`; raw numbers in `runs/exp180_t3_beyond_bank/` (gitignored).

| Arm (both mice, Δ vs MBR) | f0 | f1 |
|---|---:|---:|
| MBR glyph AND consensus(top-32) ≥ 0.1 | −0.046 (z −2.79) | +0.000 (z 0.01) |
| MBR glyph AND consensus ≥ 0.2 | −0.42 (z −9.2) | −0.38 (z −9.8) |
| top-1 glyph | −2.07 | −1.30 |
| MBR glyph OR consensus ≥ 0.5 | −4.11 | −3.78 |
| thresholded consensus, K 8/32/128, t 0.2–0.6 (best c8_t0.5) | −6.7 to −8+ | −6.0 to −7.2 |

No arm is positive in any MBR-expected-utility quartile on fold 0 (top quartile ≤ 0 for all arms); the smoke hint did not hold.

Reading: crisp bank glyphs are already the right T3 output. Consensus images cost 4–9 OCF (extra and conflicting strokes inflate the union energy more than shared strokes add). Pruning low-support strokes from the MBR glyph is neutral at best. T3 gains have to come from the posterior, not the emitted image.
