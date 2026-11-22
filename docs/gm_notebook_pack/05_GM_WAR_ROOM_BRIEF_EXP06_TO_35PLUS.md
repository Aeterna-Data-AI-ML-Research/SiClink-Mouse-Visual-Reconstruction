# 05 — GM War-Room Brief: exp06 → 35+

- **AUTHORITY:** `PRIMARY CANON`
- **ROLE:** Bottleneck & hypothesis spec
- **AS_OF_UTC:** `2026-11-21`
- **SUPERSEDES:** All prior ScClink Gemini chat threads (Setup / Abort A40 / Exp05 Decision / meta list_sources)
- **COMPILER:** `scripts/build_gm_notebook_pack.py`
- **REPO_ROOT:** SiClink BCI Challenge local workspace
- **SAFETY:** No NPZ / glyph pixels / predictions / tokens in this pack.
- **SUBMIT_GATE:** `ALLOW_KAGGLE_SUBMIT = False` remains the repo hard lock (does **not** mean zero historical Kaggle uploads).

---

## The mathematical problem

- Current Public LB: **22.63617** (exp03 pixels).
- #1 Public LB: **35.33859** (gap **+12.70242** OCF).
- Objective: raise `(S1+S2+S3)/3` under task-decoupled gates (S1>19.92522, S2>23.66594, S3>17.91860).

## Gap decomposition examples

Equal-mean arithmetic (illustrative target profiles — not measured LB task splits):

| Profile | S1 | S2 | S3 | EM |
|---|---:|---:|---:|---:|
| Current 2-fold floors (proxy) | 19.93 | 23.67 | 17.92 | 20.50 |
| Example 30+ | 24 | 36 | 30 | **30.00** |
| Example 35.3 (#1-ish) | 28 | 44 | 34 | **35.33** |
| Example balanced 35 | 35 | 35 | 35 | **35.00** |

Because weights are equal, a +3 OCF lift on any single task moves EM by +1. Closed-set (S2+S3) owns 2/3 of EM; open-set S1 still blocks #1 if left near 20.

## Structural levers not yet exploited by shipped `exp03`

### 1. Forward encoding `p(spikes | image)` + Bayes inversion (highest expected $/GPU-hr)

- Every mouse has **2,748 images × 16 trials = 43,968** labeled spike responses in the full bank (`runs/exp03_inductive/metrics.json` → `refit.bank.*.n_fit = 43968`).
- Fit a shared spatial CNN / Gabor-factorized forward model with per-neuron retinotopic × temporal readout; rate `softplus(f_θ(I))`.
- **S2/S3:** score each candidate glyph `I_c` by Poisson (or Gaussian) log-likelihood `log p(spikes | I_c)` fused with exp03 RankGauss/LDA retrieval → exact closed-set Bayes.
- **S1:** optimize / sample on a crisp glyph manifold (VQ-VAE / binary stroke AE trained on `pictures.npz` ≥128) guided by forward likelihood + retrieval prior — prevents haze collapse.
- Ablation plan: (a) likelihood-only Top-M vs exp03 Top-M on Fold-0/1 S2; (b) fuse LL + exp03 scores; (c) promote iff 2-fold S2/S3 beat floors; (d) only then open-set manifold search for S1.

### 2. Exact `ocf_cuda` MBR on Top-M finalists (replace unaligned Soft-IoU proxy)

- exp03 Soft-IoU↔OCF corr `S_pair_corr_r ≈ 0.537`; exp02 hybrid audit `r ≈ 0.618` — proxy is useful but not exact (host uses ±10° / ±2 px + warp).
- Ablation: keep retrieval Top-M (M∈{16,32,64}); rerank finalists with official `src.ocf.score` / `ocf_cuda` only (no N×C live loops). Promote per-task if 2-fold beats floors.

### 3. 2,748-way block bijection & session5 alignment (Task2/3)

- Each `(mouse, session)` closed-set block has **2,748** samples — natural 1-to-1 assignment setting (temperature-scaled Sinkhorn already probed as `exp03_sinkhorn` in metrics; tag **transductive** separately per `docs/compliance.md`).
- mice2 session4/session5 drift is the documented weak link (`reports/gm_ml_audit_and_baseline_report.md`).
- Ablation: inductive baseline vs block-ZCA/CORAL vs Sinkhorn; report inductive and transductive numbers separately; promote only if gated floors clear.

## Ranking heuristic for exp06 (expected EM gain / GPU-hour)

1. **Forward encoder LL fusion on S2/S3** — uses all 43,968 responses; directly attacks 2/3 of EM; clear Fold gates.
2. **Exact OCF MBR on Top-M** — cheap once Top-M is small; converts proxy mismatch into host-aligned wins.
3. **Session5 / Sinkhorn alignment** — high upside on S2 for mice2; compliance tagging required.

Hard stop: any head that loses a task floor is discarded; ship exp03 pixels for that task.

