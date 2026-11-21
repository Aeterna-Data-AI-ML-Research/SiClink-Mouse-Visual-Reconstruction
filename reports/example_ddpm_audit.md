# Official `example/` DDPM audit (participant_package_en)

## Spike featurization
- `count_spikes(block, bin_ms=50)` → fixed-length count vector per sample (log1p inside the spike encoder).
- Train NPZ trials are per-repeat samples; predict averages counts across repeats of the same stimulus before sampling.

## Model grouping
- **Task1 / Task3:** one checkpoint per `(mouse, session)`.
- **Task2:** one checkpoint per mouse with `session=None` (pooled across train sessions).
- Train/val split inside `fit` is by **picture ID** (10% held-out pictures), not by session — so the stock example is **not** Fold-0 session-holdout leak-free.

## Architecture (`example/model.py`)
- Conditional DDPM, **64 diffusion steps**, cosine schedule, **v-prediction**, Min-SNR weighting.
- Compact U-Net: 16→32→64 channels, residual blocks with FiLM from `time_emb + spike_emb`.
- Classifier-free guidance: 10% condition dropout in train; CFG scale **1.5** at sample time.
- AMP: `torch.autocast(..., dtype=bfloat16)` on CUDA during train/sample.
- EMA decay **0.999** saved as the deployable weights.

## Predict
- `K=1` sample per test item (seeded generator); PNG export via `src.submission`.
- No OCF medoid / multi-sample selection in the stock pipeline.

## Implications for SiClink Fold-0
- Leaderboard ~35 needs stronger conditioning + multi-sample OCF selection + closed-set crisp MBR.
- Our Fold-0 audit retrains on **session-holdout Fold-0** (leak-free) and compares `K=1` vs `K=8` `ocf_cuda` medoid.
