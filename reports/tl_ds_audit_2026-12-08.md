# TL DS audit — path from 47.89 (2026-12-08)

Live copy: https://claude.ai/artifact/5kJyyb1Giy9P5AbzWw66zn

Read-only review of docs, reports, `siclink/`, `scripts/`. `runs/` evidence is gitignored, so numbers come from committed docs and code, not reproduced.

## Verdict
The process is the bottleneck: decisions use a noisy local proxy with strict gates, while the public LB (= final score, no private holdout) is an exact read once per day. Banked near-misses plus two cheap T3 levers ≈ **+0.5 to +1.5 LB**. Closing 11.7 to #1 needs a step change; the only candidate is the T2 new-day shift.

## Challenged assumptions
1. **CV is a weak test proxy.** CV→LB transfer swings 5x (T2 Sinkhorn CV +2.4 → LB task +5.07; EXP122B CV +1.57 → +0.69). Shipped fold refs give ≈39–41 equal mean vs LB 47.89, so which task holds the extra ~8 points is unknown. CV also uses a 2408 bank (test 2748), 3 T3 train repeats (test 4), 3 T2 train days (test 4).
2. **Gates kill real gains and favour the wrong fold.** f0 (session4 held out) is the only forward-in-time fold; f1–f3 interpolate. exp156 and exp148 passed f0 and failed or were null on f1. z ≥ 2.5 on T2 needs Δ ≈ 0.65 (+0.2 LB). exp149c was positive on both outer folds and killed only by the +0.30 bar. Proposed LB-candidate bar: pooled Δ > 0, z ≥ 1.5, worst mouse ≥ −0.5, f0 primary for T2; the LB A/B decides.
3. **One untested decode gap.** Shipped T3 decode is per-row `argmax(revised @ utility.T)`; each T3 block holds every glyph once, but no bijection is used. exp132 decoded per row; the Nov-26 Sinkhorn-on-S3 result was on the old stack.

## Ranked plan
| # | Action | Expected LB |
|---|---|---|
| 1 | Per-task LB decomposition (2 blank-task probes) | info |
| 2 | LB A/B of near-misses: exp156, exp149c, exp157a, γ2 past 1.0 | +0.2 to +0.6 |
| 3 | T3 Hungarian / Sinkhorn decode on exp70 posterior (EXP166) | 0 to +0.7 |
| 4 | T3 five-seed Retriever ensemble (EXP167) | +0.15 to +0.5 |
| 5 | Size the T2 day-shift tax; low-dim posterior-weighted EM TTA if ≥ 10 pts | +0.3 to +1.3 |
| 6 | Re-tune T3 τ / smear for 4-repeat test conditions via LB | 0 to +0.3 |

Deprioritize: frozen-P rerankers, identifier α-injects, temporal SSL (exp162 α*=0), cloud nets, T1 rewrites (verify ~93 correct-ID render ceiling first).

## Hygiene
- Commit small `runs/**/CLOSURE.md` / `REPORT.json` evidence (no data) so kills are auditable.
- Check whether train target sequences repeat across blocks; if so, report it to the host as a leak.
- Document transductive decoding for prize verification.
