# Score-increase research (2026-11-24)

**Anchors:** public LB **22.63617** · local 2-fold EM **21.075** · promote needs EM **Δ≥+0.30** + paired **z≥2.5**  
**Submit:** locked · cloud $0 until MPS gate

## Diagnosis

| Finding | Evidence |
|---|---|
| Postproc saturated | τ/CSLS/MBR, FWD fuse, linear DS, font-L6 all KILL |
| Soft-CE works *as loss* | S2/mice1 KEEP Δ=+0.37 z=2.91 vs hard-CE twin |
| Soft-CE does **not** beat champion | cand abs **23.66** &lt; H1 S2 **24.22** (epochs=6, fixed τ) |
| Twin KEEP ≠ splice | Splicing soft-CE S2/mice1 would **lower** EM (~−0.09) |
| Solo path to +0.30 EM | One mouse×task needs **+1.80** OCF (slot = 1/6 EM) |
| Only floor that large | **S3/mice2 = 17.92** vs mice1 **19.81** (gap **+1.89** ≈ EM **+0.315**) |
| Soft-CE alone can’t clear promote | Even if S2both+S3m2 kept at *measured* Δ → EM **+0.11** |

```text
ΔEM = (ΔS1 + ΔS2 + ΔS3) / 3
one slot ≈ Δ_slot / 6
soft-CE KEEP +0.37 → EM +0.062   (observed)
S3/mice2 +1.89 → EM +0.315      (if floor closed)
```

Far-miss regime (Step0: only **3%** wrongs have S[pred,y]≥40) ⇒ ranking/representation, not label smoothing, is the bottleneck on S3.

## Killed (do not reopen)

- Soft-CE splice-as-is · L6 font (match OCF 14) · FWD-V1 fuse · Tower D 30 kHz · τ/dPCA-only S3/mice2 (L1 → 17.54) · n≤400 proxies

## Ranked levers (lift × Mac MPS)

| # | Lever | E[ΔEM] | Why | Gate |
|---|---|---:|---|---|
| **1** | **S3/mice2 inductive session-align** (new feature / CORAL–quantile on train days → adapter → hybrid Exact MBR) | **+0.15–0.45** | Only solo path that can clear +0.30; L1 retunes failed | vs floor **17.9186**; Fold0 Δ≥+0.20; package only if EM path ≥+0.30, z≥2.5 |
| **2** | Soft-CE **on H1 stack** (epochs≥8 + per-slot τ/CSLS; gate vs **champ abs**) | +0.05–0.20 | Neigh20 rose everywhere; abs gap is the issue | KEEP iff cand **>** champ slot abs and path EM≥+0.10 |
| **3** | S2/mice2 session5 align | +0.08–0.25 | mice2 day-corr weaker; soft-CE almost kept | Beat true per-mouse S2 baseline; no S2/mice1 regress |

External signal (arxiv 2601.11108): primate visual decode with **simple models + contrastive/NT-Xent to stimulus embeddings** — aligns with soft-CE/eOCF direction but needs champion-strength decode, not a weak twin.

## Recommended next experiment (one)

**S3/mice2 session-aligned inductive adapter** on MPS, full Val-S3=7224, hybrid Exact soft-MBR, paired vs floor 17.9186.  
No package / no submit unless EM path clears +0.30. Soft-CE S2/mice1 stays an ablation, not a splice.

## Scoreboard after research

| Item | Status |
|---|---|
| Champion EM / LB | 21.075 / 22.63617 |
| Soft-CE | 1 KEEP twin-only; **NO_PROMOTE** |
| Next | S3/mice2 inductive (not another τ retune) |
