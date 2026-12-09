# EXP189 (T1 render fidelity) and EXP190 (T2/T3 loss diagnostics) — 2026-12-09

Mac, guarded, lowest free RAM 69 %. Scripts `scripts/run_exp189_t1_render.py`, `scripts/run_exp190_loss_diag.py`; figures in `runs/exp189_t1_render/figs/`, `runs/exp190_loss_diag/figs/` (local only).

## EXP189 — T1 render fidelity: at ceiling (no lever)
- All 2,748 bank glyphs have known codes. Shipped render of the correct char vs the official image: mean **98.79** OCF (median 99.36, p1 91.1); 773 pixel-exact. CV folds 4/5: 98.79 / 98.91. The old "~93 correct-ID ceiling" was stale.
- 24 single render variants on a random half (threshold, resampling filter, ±stroke weight, ±scale, centering, half-pixel shifts): all lose to shipped (bicubic −0.41, box −1.13, ±1 hi-res px stroke −4 to −5, threshold −7 to −15, ±1 % scale −11.5, half-px shift / mass-centering −19 to −20). Per-glyph oracle over variants: +0.21 (< +0.3 gate). Folds 4/5 not rebuilt.
- T1 gains must come from identification, not rendering.

## EXP190 — where T2/T3 lose OCF
- T3 (exp70 CV, 28,896 rows): mean 22.58; exact hits 4.2 % of rows → 18 % of score; misses average 19.2 (p10–p90 10.0–31.4).
- Truth rank in the T3 posterior: top-1 5.2 %, top-10 20 %, top-100 54 %, top-500 83 %. Mean OCF by truth rank: 1 → 70.8, 2–5 → 31.0, 6–20 → 23.5, 21–100 → 19.9, >500 → 15.2.
- Miss OCF ≈ 19 regardless of glyph ink/complexity; exact-hit rate falls from 9.3 % (lightest fifth) to ~2.4 % (densest fifth). Per mouse: mice1 24.67 (6.1 % exact), mice2 20.48 (2.2 % exact).
- T2 (exp168 outer, 19,264 rows): mean 37.24; exact 20.9 % → 56 % of score; misses average 20.7.
- Reading: T2/T3 are won by exact identification; a wrong pick is worth ~19–21 almost regardless of visual closeness. Each +1 pp of T3 exact hits ≈ +0.8 T3 OCF. MBR's partial-credit hedging is already near its floor; the lever is moving truth to rank 1.
