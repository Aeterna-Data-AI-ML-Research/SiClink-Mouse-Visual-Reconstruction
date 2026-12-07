# SiClink research state, 2026-12-07

Scope: local Mac MPS/CPU only. `ALLOW_KAGGLE_SUBMIT = False`. No cloud, no packaging, no edits under `sources/`. Live LB 47.89 (shipped EXP121 stack). Leader 59.62. Deadline 2027-01-20.

## Bottom line

No locked-gate pass this session. Exp154–157 are closed. The closest miss is exp157(a) forward-twin synthetic pairs (outer mean +0.476, z 2.21 < 2.5). The shipped T1/T2/T3 stack stands.

## Literature coverage (verification + three executed gaps)

User-listed input-representation and supervision items were checked against the record, then the three previously unchecked items were run on fold 0 under the locked protocol.

| Item | Prior status | Exp | Fold-0 result |
|---|---|---|---|
| Binned firing rates / Anscombe | shipped in T2_1 view | — | shipped |
| ISI / first-to-spike features | partial (exp72 KILL; 1 burst dim in 10U) | **exp157(c)** | **KILL (inner)** −0.254 / −1.03 / −2.85 |
| Receptive-field / spatial ON/OFF | partial (exp104) → **exp160** | **exp160** | **KILL (inner)** α*=0; signed ≤ unsigned |
| Hybrid learnable spike embeddings | Spike-CLIP / forward V1 / HGRM KILL | — | killed earlier |
| Forward simulator / twin synthetic pairs | not tested as identifier augment | **exp157(a)** | **KILL_OUTER** mean +0.476, z 2.21 |
| CLIP / temporal-consistency SSL | Spike-CLIP KILL; temporal SSL untested | — | temporal-consistency **still untested** |
| Uncertainty-aware hybrid decode | adaptive τ / risk KILL; no learned gate | **exp157(b)** | **KILL (inner)** best −0.001 |
| Flow matching | engine1 KILL | — | killed earlier |
| Explicit IFR exponential kernels | not tested → **exp159** | **exp159** | **KILL (inner)** α*=0; exact ≤ control |

## Results this session

### T2 primary likelihood / decode
- **EXP154 NB view:** corrected kernel (self-check vs Poisson). Fold-0 mean gain −0.045. KILL. Earlier −1.87 / −2.91 runs were kernel bugs (quarantined). `runs/exp154_t2_nb_view/CLOSURE.md`.
- **EXP155 whitened Gaussian identifier:** inner −0.041 / −0.577 / −1.664. KILL. `runs/exp155_t2_whitened_gauss/f0/CLOSURE.md`.
- **EXP156 tau × top-K restricted MBR:** fold 0 outer +1.119, z 5.35 PASS; fold 1 inner shipped best (gain 0) → **NOT PROMOTED**. `runs/exp156_t2_decoder_select/CLOSURE.md`.

### T2 next three (EXP157, fold 0 only)
- **(c) timing:** first-spike bin + burst fraction → whitened Gaussian. Best α 0.1 gain −0.254. `KILL_INNER_SHIPPED_BEST`. `runs/exp157_t2_next_three/timing/f0/CLOSURE.md`.
- **(b) uncertainty gate:** sigmoid(a+b·z) on shipped posterior entropy × exp155 identifier. Best (−1,1)×α0.25 gain −0.001. `KILL_INNER_SHIPPED_BEST`. `runs/exp157_t2_next_three/gate/f0/CLOSURE.md`.
- **(a) forward twin:** ForwardV1Real (1.24M params, 40 ep, weak fit 1.00→0.97) + k synthetic residual days. Inner best k1 α0.1 +0.002; outer mice1 +0.557, mice2 +0.394, mean +0.476, z 2.21. `KILL_OUTER` (z gate). Outer day consumed; no re-tune; fold 1 not authorised. `runs/exp157_t2_next_three/twin/f0/CLOSURE.md`.

## Overall state (incremental)

| Family | Status |
|---|---|
| T2 NB view (exp154) | KILL (fold 0) |
| T2 whitened Gauss ID (exp155) | KILL (inner) |
| T2 decoder select (exp156) | NOT PROMOTED (f0 pass / f1 null) |
| T2 forward-twin synth (exp157a) | NOT PROMOTED (KILL_OUTER, z) |
| T2 uncertainty gate (exp157b) | KILL (inner) |
| T2 first-spike timing ID (exp157c) | KILL (inner) |
| Prior families (see 2026-12-06 state) | unchanged |

## Caveats
- Exp157(a) twin fits weakly; this is a partial test of the forward-twin idea.
- Exp157(a) outer day has been read once for the selected setting. Further work needs a new experiment and a fresh outer day.
- One MPS hang occurred during twin training (`waitUntilCompleted`); restarted from scratch with deterministic inner losses. Hang log kept as `run_hung_mps_attempt2.log`.

### T2 IFR kernels (EXP159, Codex RUN_B)
- Causal 8 ms exp kernel → 10×25 ms windows; whitened Gauss ID; bin-smear control.
- Inner: α*=0; exact −0.030/−0.121/−0.390 at α 0.05/0.10/0.20. KILL before outer.
- Closure: `runs/exp159_t2_exp_ifr/f0/CLOSURE.md`. Consult: `.cache_tmp/exp159_consult/answer.md`.

### EXP158 note
First run died after 2/6 inner twins. Retry resumed from ckpts (solo MPS); q0/q1 reused, q2 training live. Incomplete until `SELECTION_LOCK.json` / `REPORT.json`.

### T2 ON/OFF ink (EXP160, Codex)
- DoG σ1−σ3; split [|D|,D]/√2 vs unsigned |D|; ridge→neural. α*=0. KILL.
- Closure: `runs/exp160_t2_onoff_ink/f0/CLOSURE.md`.

## Next levers (not started)
1. Temporal-consistency self-supervision (supervision gap).
2. Finish EXP158 retry (fold 1 stronger twin; in progress).
3. A T3 ranking signal that is not a retriever loss (unchanged from 2026-12-06).

Canon kill table: `docs/research_status_lb4789.md`. Prior day: `reports/research_state_2026-12-06.md`.
