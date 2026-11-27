# Grandmaster 40+ reassessment — 2026-11-26

**LB (verified):** 24.32489 (`exp10_mt_s2_sinkhorn`)  
**B3 fallback (immutable):** `exp_b3_t1_open_LOCKED` `547a6bd4…` — **local** open-T1 KEEP; **projected** LB ~29.4 if T1-only on live — **not success**  
**Objective:** **40+ on actual LB**. Stretch 45+.  
`ALLOW_KAGGLE_SUBMIT=False`. Astra xhigh: quota-dependent; this doc is evidence-backed regardless.

---

## P0 — Path to 40+

### Matched local task scores (Fold-0 champ PNG-parity, oracle run)

| Task | Local champ OCF | Oracle top-20 | GT in top-20 | Median GT logit rank |
|---|---:|---:|---:|---:|
| S1 | **20.08** | ~33.7 | n/a (0% in closed support) | — |
| S2 | **24.65** | ~60.7 | 33–52% | 18–47 |
| S3 | **18.70** | ~42.5 | **15–22%** | **115–178** |
| Equal-mean (local) | **~21.1** | — | — | — |

**LB vs local:** LB 24.32 > local EM ~21 because Sinkhorn T2 + package mix; do not equate them.

**B3 T1 (local CV, open-NN):** F0 32.0/25.6; F1 43.7/26.9; 4-slot mean **~32.1**.  
**Projected LB if T1-only splice on live:** ~29.4 — label **PROJECTION**, not LB.

### Arithmetic for 40+ (equal-mean, not N-weighted)

| Scenario | T1 | T2 | T3 | EM | Label |
|---|---:|---:|---:|---:|---|
| Live now | ~20–24 mix | ~25–28 | ~18–20 | **24.32** | **LB** |
| B3 T1 projection | ~32 | live T2 | live T3 | **~29.4** | **PROJECTION** |
| Min 40 with B3 T1 | 32 | 50 | 38 | **40** | target local/LB |
| Top-20 oracle + B3 T1 | 32 | 61 | 42 | **~45** | **LOCAL ceiling sketch** |
| Leaders | ? | ? | ? | **56.8** | **LB** |

**Blocking tasks:** **S3 ranking** (GT rarely in top-20) and **S2 ranking** (large top-20 gap). T1 open-set is partially relieved by B3; remaining gap to 40 is **~10–15 EM points**, almost all from T2/T3 representation.

### Error taxonomy (oracle-corrected)

| Class | Evidence | Share of 40-gap |
|---|---|---|
| **Ranking / neural representation** | S3 median rank 115–178; S2 top-20 hit ~40% | **Dominant** |
| Retrieval / assignment (Sinkhorn/MBR) | Adaptive MBR KILL; Sinkhorn saturates vs sinkhorn_only | Small once GT∈top-k |
| Session alignment | C1 Procrustes cloud **KILL** (−10 to −15) | Harmful if naive |
| Reconstruction (pixels) | Engine1 KILL | Not the leader path |
| Metric fork | Forbidden / MBR near-miss | Not 15+ EM |

Oracle file labels bottleneck `POSTERIOR_CALIBRATION_OR_MBR` — **misleading for S3**: calibration cannot promote GT from rank 150 into MBR shortlist. Treat as **RANKING**.

### Rejected ledger (kill ≠ class death)

| Kill | What failed | Still open if materially new |
|---|---|---|
| Engine1/2, CLIP-RGB | Generative / natural-image tower | Glyph-contour tower (B3) **worked for T1** |
| B1 forward LL fuse | Weak fuse vs base | Pure MAP encoding / inverse opt without Zi fuse |
| B2 unit-token contrastive | unit_only ≪ base; F1 mice2 flat | CE closed-set head, longer train, S3-only |
| B3∘SK, Sinkhorn grids | No beat sinkhorn_only | — closed for τ/iters |
| B3-on-S3 fuse | Δ<0.30 | Stronger temporal encoder then contrastive |
| B5 trial attn CE | Overfit −4 OCF | Denoise-to-pool target (not attn CE) |
| C1 session Procrustes | Unlabeled cloud destroy held | CCA/glyph-paired only on train; held via invariant latent |
| CORAL/EM-Procrustes/H2/H4/R3/NMF/distill | Specific forms | See new list below |
| Adaptive Exact MBR | Near-miss/KILL | Pointless until ranks improve |

---

## P1 — Architectures with credible multi-point potential

| Rank | ID | Idea | Why multi-point | Feasibility | Est. EM if works |
|---:|---|---|---|---|---|
| 1 | **D1** | **Single-trial → multi-trial denoise** then closed retrieval (T3 first) | Directly attacks S3 noise; oracle says ranks are terrible | CPU/MPS, full Val-S3 | +2–6 EM |
| 2 | **D2** | **Session-invariant latent** (gradient reversal / IRM on session ID) + retrieval | C1 failed *feature* Procrustes; invariant encoder is different | MPS | +1–4 EM |
| 3 | **D3** | **Hard-negative OCF-aware CE** (confusers from ExactPair S) in adapter | Soft-CE twin-gate ≠ mined OCF negatives | CPU | +1–3 EM |
| 4 | **D4** | **Forward encoding MAP** (Poisson/Gaussian on Gabor(glyph)→spikes), bank argmax, **no Zi fuse** | B1 fused; pure encoding retrieval untested as sole head on S3 | CPU | +0–5 (high variance) |
| 5 | **D5** | Hybrid retrieve top-k + stroke residual on disagreement mask | Generators alone killed | Med | +1–4 |

Literature anchors (public, competition-eligible if documented): CEBRA / contrastive neural latents; Poisson GLM encoding + stimulus optimization; demixed PCA / session-invariant factors — implement from scratch or public code with license note; **no CCF** in this dataset.

---

## P2 — Execute now

**Execution log (LOCAL CV):**

| Exp | Result |
|---|---|
| D1 ST→MT denoise S3 | **KILL** Δ −0.93/−0.71 |
| D3 OCF soft-CE | no promote (max Δ +0.31 mice1; mice2 ≤0) |
| D2 session-invariant GRL | **PARTIAL only** F0 S2 mice1 +2.44 / mice2 +0.19; F1 S2 +0.44 / +0.36 — **fails Δ≥0.50 both mice; F0 mice1 gain does not transfer** |

Objective remains **40+ LB**. Session-invariance is a live thread (not killed class) needing mice2-capable form; parallel: D4 encoding MAP / ≥300k temporal CE on S3 with MPS gate.

**Resource gate (do not silently lower 40+):** multi-point S2/S3 nets ≥300k params that beat CHAMPION by ≥+0.5 on mice1 Fold-0 full Val may later need **authorized cloud GPU** under AGENTS.md — request explicitly when MPS gate clears. Until then: CPU/MPS only.

---

## Success framing

| Band | Meaning |
|---|---|
| <30 LB | Insufficient |
| 30–35 LB | Intermediate (B3 projection sits here) |
| 35–40 LB | Promising |
| **40+ LB** | **Objective** — only actual leaderboard |

Local CV and LB projections must stay separately labeled. B3 remains immutable fallback, not termination criterion.
