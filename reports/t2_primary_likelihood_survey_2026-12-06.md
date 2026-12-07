# T2 primary-likelihood survey, 2026-12-06

Question: which primary-likelihood families could improve the T2 view/time/match evidence (the selection-ceiling lever in `docs/research_status_lb4789.md`), and which are not yet in the record?

## Checked against the record

| Family | Literature | Record status |
|---|---|---|
| Gaussian encoding likelihood (shrinkage) | general | **Tested**: `runs/exp13_encoding_likelihood_f0`. Fold 0 mixed (S2 mice1 +1.43, S2 mice2 +0.09, S3 mice2 −0.12). Ran against the older exp10 champion, not the T2_1 stack. Not promoted. |
| Covariance / LDA residual models | general | **Tested**: exp122B LDA (shipped), exp134 10U LDA, exp148 per-mouse LDA (fold 1 KILL). |
| Identifiers (ridge, contrastive, RBF, kNN, CCA, whitened Gauss, timing, gated, twin-synth) | general | **Tested**: exp151–152, exp155, exp157(a/b/c). All KILL or NOT PROMOTED (exp157a z-gate near-miss). |
| Neural primaries (ConvNeXt, Spike2Vis, HGRM, bijection) | general | **Tested**, all KILL. |
| NB count likelihood in T2 view | J Neurosci 2024 | **Tested**: exp154. Fold-0 mean −0.045. KILL. |
| Restricted MBR decode (tau × top-K) | decode-only | **Tested**: exp156. NOT PROMOTED (f0 pass, f1 null). |
| Poisson gain-invariant likelihood | T1 path | Used in T1 (`gain_invariant_poisson_ll_np`). T2 view uses `gain_ll` (Poisson profile). |

## Candidates still open (after 2026-12-07)

1. **Latent-factor (shared variability) likelihood.** J Neurosci 2024 + NeurIPS 2025 latent-factor paper. Covariance / LDA residuals already covered (exp122B, exp134, exp148); marginal gain uncertain.
2. **Explicit IFR exponential kernels** (input-representation gap; not the same as binned Anscombe).
3. **ON/OFF ink-channel split** (spatial polarity; exp104 retinotopic twin was a different test).
4. **Temporal-consistency self-supervision** (Spike-CLIP killed; temporal SSL not tested).

## Ruled out / closed this lever
- **NB view (candidate 1 from the original survey):** executed as exp154 → KILL.
- Few-shot in-context decoders (BrainCoDec) and MEIcoder: not transferable without a new generator.
- Poisson-NLL latent dynamics (TE-ViDS): same family as killed neural primaries.

## Recommendation (updated 2026-12-07)
NB is closed. Prefer an untested primary-evidence gap (IFR kernels, ON/OFF split, or temporal-consistency SSL) under the locked protocol. Do not re-tune exp157(a) on its consumed outer day. Rollup: `reports/research_state_2026-12-07.md`.

## Sources
- Calibrating Bayesian decoders of neural spiking activity, J Neurosci 2024. https://doi.org/10.1523/jneurosci.2158-23.2024
- Modeling Dynamic Neural Activity by Combining Naturalistic Video Stimuli and Stimulus-Independent Latent Factors, NeurIPS 2025. https://proceedings.neurips.cc/paper_files/paper/2025/file/1d485d337d5622bdb1462333f4247522-Paper-Conference.pdf
- TE-ViDS: Time-Evolving Dynamical System for Learning Latent Representations of Mouse Visual Neural Activity. https://arxiv.org/html/2408.07908v3
- MEIcoder, NeurIPS 2025. https://proceedings.neurips.cc/paper_files/paper/2025/file/9fb41af001491f461ac87374c7759efc-Paper-Conference.pdf
