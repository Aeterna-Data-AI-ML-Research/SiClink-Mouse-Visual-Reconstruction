# T2/T3 Breakthrough Plan — post B3 T1 lock

**Date:** 2026-11-26  
**Preserve:** `submissions/exp_b3_t1_open_LOCKED` (`547a6bd4…`), `exp16_rc5_sk_s2t3`, `exp16_rc5_sk_s2_LOCKED`  
**Do not repeat without new evidence:** B2 unit-token, B5 trial-attn, B3-on-S3 fuse, B3∘Sinkhorn vs sinkhorn_only, CORAL/EM-Procrustes, Engine1/2 CLIP-RGB.

Live LB package: **`exp10_mt_s2_sinkhorn` @ 24.32489**. Candidate T2/T3 parent is **exp16**, not live exp10 — any submit must disclose that T2/T3 also move vs LB.

## Target arithmetic (equal-mean)

To reach 40 with T1≈35 (B3 open CV mean): need `(T2+T3)/2 ≈ 42.5`.  
With T1≈30 packaged inductive: need T2/T3 mean ≈45.  
Oracle Fold-0: T2 top-20≈61, T3 top-20≈42 — headroom is **ranking / representation**, not MBR polish.

## Ranked new arms (materially distinct)

| ID | Method | Why new | CPU feasibility | Promote |
|---|---|---|---|---|
| **C1** | **Cross-session neural alignment** — fit linear/orthogonal Procrustes or CCA on *shared glyphs* across train sessions only; apply to held session before whitening | Distinct from killed CORAL (global moment match) / EM-Procrustes on logits; here align **features** with glyph-paired anchors | Fold-0 Val-S2 both mice | Δ≥+0.30 both vs **sinkhorn_only** (T2) / soft_mbr (T3) |
| **C2** | **Population normalization** — per-session unit-rate / SNR reweight + soft-clip before multiscale; optional Mahalanobis whitening of population | Not Sinkhorn; addresses mice2 fragility | Fold-0 S2/S3 | same |
| **C3** | **Single-trial denoising encoder** — autoencoder / residual denoise on (U×T) cubes trained with glyph-ID CE; decode to improved Z for closed retrieval | Not B2 transformer; not Engines diffusion | mice1 F0 S3 n=7224 | Δ≥+0.30 both mice then F1 |
| **C4** | **Metric-aware retrieval** — train spike embed with batch soft-OCF / soft-IoU **targets** from ExactPair S (already in `train_residual_adapter_ocf_soft`) but with **new** hard-negative mining from top-k OCF confusers | Prior soft-CE twin-gate issues → only retry with mined confusers + full-fold z gate | Fold-0 S2 | vs sinkhorn_only |
| **C5** | **Joint retrieval–reconstruction** — retrieve top-k bank glyphs; learn residual stroke/contour correction **only on pixel disagreement masks**; OCF-score blend | Pixel generators alone killed; hybrid conditioned on retrieved ID is new | Demo then F0 S2 n≤full | multi-point or kill |

## Execution order

1. Finish B3 presubmit audit → SUBMIT_RECOMMENDED or HOLD (no submit without unlock).  
2. **C1** Fold-0 Val-S2 feasibility (cheapest multi-point bet).  
3. **C2** if C1 fails mice2.  
4. **C3** for T3 single-trial bottleneck.  
5. C4/C5 only after representation baseline moves.

## Stop rules

- No cloud GPU until MPS ≥300k solo gate.  
- No overwrite of LOCKED packages.  
- No Sinkhorn τ grid / B2/B5/B3-S3 reruns.  
- KEEP requires 2-fold Δ≥+0.30 and z≥2.5 vs the **true T2/T3 comparator** (sinkhorn_only for locked T2).
