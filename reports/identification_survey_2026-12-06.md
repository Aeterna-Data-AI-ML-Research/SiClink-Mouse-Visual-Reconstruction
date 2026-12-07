# ML techniques for glyph identification from mouse V1 spikes — survey (2026-12-06)

Scope: identifying which stimulus (seen glyph, or open-set glyph for T1) produced a population response, as used by the T2/T3 retrieval step. Scored locally by exact PNG-parity OCF of the decoded glyph. Mac MPS/CPU only; no cloud.

## What the project already runs (for reference)

| Family | Where | Status |
|---|---|---|
| Generative Gaussian likelihood (Anscombe view LL, GEVP time, matcher cosine) + MBR decode | T2_1 `L_base` (`scripts/run_exp121_phase0.py`) | shipped |
| Closed-form LDA residual evidence (EXP122B) | T2 | shipped |
| Contrastive dual-tower retriever (640-d encoder, 160-d embedding, hard negatives) + union LR reranker | T3 exp69 / exp70 | shipped |
| KRR / Y9 centroid retrieval | baseline | reference |
| Frozen Sensorium Mouse-V1 core + Gaussian readout | EXP143 | KILL (small FEV gain, worse bilinear R@20) |

## Recent literature (mouse V1 / visual identification)

- **Visual-Neural Alignment (VNA)** — discriminative contrastive alignment of stimulus and neural embeddings, evaluated as retrieval; reports AUC ~0.997 on mouse movie data. Shows that discriminative encoding/decoding beats direct regression. arXiv:2511.04096.
- **DINA (Dual-Tower Image–Neural Alignment)** — contrastive dual tower aligning intermediate feature maps; on mouse V1 two-photon data with 2,800 natural images, 280-way retrieval reaches **36.8% top-1, 60.5% top-5** (4 mice). Finds decoding mainly driven by coarse low-level structure. arXiv:2605.04309.
- **MEIcoder** (NeurIPS 2025) — reconstruction from V1 via neuron-specific most-exciting inputs with SSIM loss and adversarial training; strongest on small datasets (1k–2.5k neurons, <1k training points). Reconstruction, not identification. Reports SSIM 0.331 on Sensorium 2022 data.
- **Sensorium-Viz** — diffusion transformer with neuron-embedding module for V1 reconstruction; synthetic-response augmentation improves reconstruction >30%. Generative, expensive.
- **Foundation model of neural activity** (Nature 2025, s41586-025-08829-y) — large pretrained encoder for mouse visual cortex that generalizes to new mice and stimulus types. Encoding side; would need a decoder/identifier on top.
- **Sensorium 2022 winning encoder** (PMC11022733) — ensemble of encoders with object-position inputs; 15–30% gain over prior encoders for cross-subject prediction.

Takeaways for identification here:
1. Discriminative retrieval with a learned shared space (VNA/DINA family) is the dominant recent pattern for *identification*; generative reconstruction (MEIcoder, Sensorium-Viz) is a different objective.
2. DINA's 36.8% top-1 on 280 classes is a useful reference scale; our task is 2408-way on seen glyphs, so raw top-1 is not comparable.
3. Pretrained encoders help encoding; their value for identification depends on whether the embedding is trained against the identification objective.

## Technique shortlist for our data (ranked by expected verified-gain per hour)

| # | Technique | Why it may help | Cost | Risk |
|---|---|---|---|---|
| 1 | **Shrinkage LDA / multiclass ridge over glyphs on the same neural features** (discriminative linear identifier) | cheap, directly optimizes class separation; LDA residual already gave the shipped T2 gain | low | redundant with EXP122B LDA residual |
| 2 | **Contrastive dual-tower retriever for T2 (EXP69-style, trained on T2 episodes)** | VNA/DINA-style objective; T3 analogue exists and gives a real gain over KRR | medium | T3 post-hoc contrast gain was small (+0.07 over blend) |
| 3 | **Gaussian process classification / kernel ridge on glyph ink** (classical, probabilistic) | calibrated posteriors, no training loop | medium | 2408-way GP is heavy; KRR-Y9 already a baseline |
| 4 | **Ensemble of heterogeneous identifiers with learned weights (inner-LODO stacking)** | diversity across generative, LDA and contrastive scores | medium | stacking overfits when inner folds are few |
| 5 | **kNN / cosine retrieval on repeat-averaged features** | simplest discriminative baseline; check headroom | low | weak alone (prior Y9 centroid ceiling ~0.28 R@20) |
| 6 | CCA / PLS shared subspace | classical cross-modal alignment | low | close to LDA; little expected gain |
| 7 | Diffusion / MEI reconstruction then identification | reconstruction-first | very high | out of scope on Mac budget; cloud gate |

## Recommended first experiment

Technique 2 is the closest to the recent literature (contrastive identification), and it reuses cached machinery. Technique 1 is the cheapest falsification test and should run first if the consult agrees. Both must respect the locked protocol: tune on inner LODO only, exact PNG OCF on the outer day, two-fold gate (+0.30 each fold, each mouse ≥ −0.15).

## Sources

- arXiv:2511.04096 — Cross-Modal Alignment between Visual Stimuli and Neural Responses in the Visual Cortex (VNA)
- arXiv:2605.04309 — Interpreting V1 Population Activity via Image–Neural Latent Representation Alignment (DINA)
- NeurIPS 2025 — MEIcoder: Decoding Visual Stimuli from Neural Activity by Leveraging Most Exciting Inputs
- PMC13248838 — Learnable Diffusion Framework for Mouse V1 Neural Decoding (Sensorium-Viz)
- Nature 2025 s41586-025-08829-y — Foundation model of neural activity predicts response to new stimulus types
- PMC11022733 — Predicting Single Neuron Responses of the Primary Visual Cortex with Deep Learning Model

## Results so far

| Technique | Test | Outcome |
|---|---|---|
| Multiclass ridge identifier (technique 1), fused into the shipped T2 stack | fold 0, inner days, shared alpha in {0.1, 0.25, 0.5} | KILL: mean inner gain -0.50 / -1.87 / -4.15 OCF; standalone top-1 about 1%. `runs/exp151_t2_ridge_identifier/f0/CLOSURE.md` |

| Contrastive dual-tower retriever (technique 2, A) | fold 0, inner days, same alpha grid | KILL: mean inner gain -0.23 / -1.11 / -3.14 OCF. `runs/exp152_t2_identifiers/f0/CLOSURE.md` |
| RBF kernel ridge on glyph ink (technique 3, B) | fold 0, inner days | KILL: mean inner gain -0.89 / -3.15 / -6.41 OCF. Same closure |
| Cosine kNN, max over fit days (D) | fold 0, inner days | KILL: mean inner gain -0.05 / -0.57 / -2.06 OCF. Same closure |
| CCA, k 32, reg 1e-2 (E) | fold 0, inner days | KILL: mean inner gain -0.41 / -1.43 / -3.49 OCF. Same closure |
| Stacked ensemble (technique 4, C) | not run | No identifier had a positive inner signal to stack |
| Whitened shrinkage Gaussian on EXP151 features (exp155) | fold 0, inner days | KILL: mean inner gain −0.041 / −0.577 / −1.664. `runs/exp155_t2_whitened_gauss/f0/CLOSURE.md` |
| Per-unit first-spike + burst timing ID (exp157c) | fold 0, inner days | KILL: −0.254 / −1.034 / −2.845. `runs/exp157_t2_next_three/timing/f0/CLOSURE.md` |
| Uncertainty-gated exp155 inject (exp157b) | fold 0, inner days | KILL: best −0.001. `runs/exp157_t2_next_three/gate/f0/CLOSURE.md` |
| Forward-twin synthetic days into whitened Gauss (exp157a) | fold 0, inner then one outer | NOT PROMOTED: inner +0.002; outer mean +0.476, z 2.21 < 2.5. `runs/exp157_t2_next_three/twin/f0/CLOSURE.md` |

Conclusion: none of the identifier families tested so far adds a locked-gate pass to the shipped T2 stack. Exp157(a) is a z-gate near-miss with a consumed outer day; do not re-tune on it. Session rollup: `reports/research_state_2026-12-07.md`.
