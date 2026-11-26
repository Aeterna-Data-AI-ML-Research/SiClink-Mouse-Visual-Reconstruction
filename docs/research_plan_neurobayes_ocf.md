# SiClink BCI — Advanced Data Science Research Plan (NeuroBayes-OCF)

**Adopted:** 2026-11-26  
**Immutable champion:** `exp10_mt_s2_sinkhorn` · public LB **24.32489** (ref 58938457)  
**Previous floor:** `exp05_inductive` · **22.63617** (SHA `2f703a21…`)  
**Target band:** 30–35+ OCF (aspirational, not a forecast)  
**Hard locks:** `ALLOW_KAGGLE_SUBMIT=False` until unlock · `$0` cloud until MPS gate · never edit `sources/**` OCF · never revive exp09 S3 · Gate15/16 mandatory · tag `TRANSDUCTIVE`

This document is the team research canon derived from the external expert plan + local audit (`reports/project_audit_2026-11-26.md`). Execute incrementally; keep the champion until a KEEP arm clears full-fold gates.

---

## 1. Scientific assessment

Main opportunity is **metric-aligned decoding and probabilistic inference**, not larger spike→image nets.

Evidence already in-repo:
- Engine1 flow / Engine2 Spike-CLIP → **KILL**
- Task2 Sinkhorn τ=0.5 → **LB +1.69** with T1/T3 bit-exact exp05 ⇒ ≈**+5.07 Task2**
- CORAL / Sinkhorn-EM Procrustes → **KILL** vs `sinkhorn_only`
- H2/H4 Val-S3 → **KILL**; noleak unit test **PASS**
- Task1 = unresolved zero-shot; Task3 needs better single-trial extraction

Preserve champion; develop **independent task branches** with splice-only packaging.

\[
\mathrm{LB}=\frac{\mathrm{OCF}_{T1}+\mathrm{OCF}_{T2}+\mathrm{OCF}_{T3}}{3}
\]

---

## 2. Research portfolio (EV-ranked)

| Rank | ID | Direction | Task | Potential | Cost |
|---:|---|---|---|---|---|
| 1 | **R1** | Neuro-OCF / Gabor–contour decoder | T1 | Very high | Low–med |
| 2 | **R2** | Bayesian permutation inference (beyond Sinkhorn) | T2 | High | Low |
| 3 | **R3** | Neural encoding likelihood reranking | All | Very high | Med |
| 4 | **R4** | Multi-trial teacher → single-trial student | T3 | High | Med |
| 5 | **R5** | Adaptive Exact-OCF MBR | All | High | Low |
| 6 | **R6** | Information-optimal temporal spike decoding | All | High | Low–med |
| 7 | **R7** | Cross-session consensus (if rules OK) | T1/T3 | Very high* | Med |
| 8 | **R8** | Compositional stroke dictionary | T1 | High | Med |

\*Conditional on permitted unlabeled-test use; always tag `TRANSDUCTIVE`.

**Resource mix:** T1 40% · T2 Bayesian 25% · T3 distillation 25% · validation/diagnostics 10%.

---

## 3. Streams (summary)

### R1 — Neuro-OCF contour decoder (`exp11`, inductive T1)
Predict oriented / contour / stroke maps that OCF measures; fuse with exp05. Arms: ridge→16×16 contours, RRR ranks, kernel ridge, multiscale oriented filters, fuse, light glyph head. Surrogate loss only — **never fork host OCF**. Gate: ≥ **+0.50** T1 OCF vs exp05, then confirm fold.

### R2 — Beyond Sinkhorn (`exp12`, TRANSDUCTIVE T2)
Mandatory comparator: **`sinkhorn_only`**, not exp05 T2. Arms: convergence-controlled SK, per-mouse τ, partial/unbalanced OT, Hungarian, Gumbel perturb-and-MAP, Bethe/BP, multi-view consensus. Note: additive row/col offsets cancel under exact balanced Sinkhorn — re-ablate hub/CSLS redundancy.

### R3 — Generative Bayesian encoding (`exp13`)
Learn \(p(s\mid g)\); rank \(p(g\mid s)\propto p(s\mid g)p(g)\). Start with prototypes + shrinkage Gaussian / NB / ridge-from-Gabor — not a large encoder net.

### R4 — Multi-trial → single-trial distillation (`exp14`, T3)
Teacher = multi-trial (train-only / OOF); student = single-trial. Soft labels, embedding distill, spike thinning, + contour. Never leak student trial into teacher.

### R5 — Adaptive Exact-OCF MBR (`exp15`)
\[
\hat g=\arg\max_a\sum_g p(g\mid s)\,\mathrm{OCF}(a,g)
\]
Adaptive τ, top-k, confidence gate to champion, stroke-width variants, expected-OCF refine. **First diagnostic:** oracle headroom (top-5/20/100 / full bank / variants).

### R6 — Temporal feature experts (`exp16`)
Multi-bin counts, latency, ISI, exp kernels, derivatives, low-rank temporal basis; nonnegative OOF fusion; keep only if conditional gain over current stack.

### R7 — Cross-session consensus (`exp17`, TRANSDUCTIVE)
Task1 sessions share unseen glyph set (shuffled). Graph matching + cycle consistency; hard pool only with proven precision. Compliance gate required.

### R8 — Stroke dictionary (`exp18`, T1)
Train-only atoms (PCA/NMF/sparse/local); decode coefficients. No external Chinese OCR models unless eligibility documented.

---

## 4. Immediate execution order (authorized)

1. **OCF oracle headroom audit** (Day 1) → bottleneck class  
2. **Adaptive Exact-OCF MBR** (`exp15`)  
3. **Bayesian permutation / Sinkhorn ablations** (`exp12`) vs `sinkhorn_only`  
4. **Neuro-Gabor contour decoder** (`exp11`)  
5. **Multi-trial distillation** (`exp14`)

---

## 5. KEEP / KILL (research)

| Criterion | KEEP |
|---|---|
| Mean task ΔOCF | ≥ +0.30 |
| Paired grouped-bootstrap z | ≥ 2.5 |
| Both folds | Δ > 0 |
| Worst-mouse | ≥ −0.25 vs base |
| Unchanged tasks | Bit-exact vs current champion |
| Official metric parity | PASS |
| Gate15/16 | PASS |
| Independent confirmation | Positive |
| Compliance | PASS (+ `TRANSDUCTIVE` tag if needed) |
| Cloud | $0 until MPS gate |

Do **not** silently relax Gate15. Review explicitly if a validated novel recon is blocked only by proximity.

---

## 6. Stop list

Generic flow matching · larger Spike-CLIP · global CORAL · Sinkhorn-EM Procrustes as tested · H2/H4 sweeps · exp09 S3 · large diffusion (defer) · cloud until local proof · LB-chasing hyperparam spam.

---

## 7. Target architecture: NeuroBayes-OCF

```text
spikes → features (+ temporal experts)
        ├─ discriminative (exp05/10)
        ├─ generative likelihood (R3)
        └─ compositional Gabor/strokes (R1/R8)
              ↓ calibrated fusion
   T1 open-set contour | T2 Bayesian assign | T3 distilled single-trial
              ↓ adaptive Exact-OCF MBR
   per-arm KEEP/KILL → champion fallback → Kaggle CSV only
```

Build incrementally; splice per-task onto `exp10_mt_s2_sinkhorn`.

---

## 8. LB math (scenario calculator only)

ΔLB = (ΔT1 + ΔT2 + ΔT3) / 3.  
To reach 30 from 24.325 needs **+17.03** total task OCF points (sum of three task means).

---

## 9. 14-day roadmap (proposed, not a commitment)

| Day | Activity | Deliverable |
|---:|---|---|
| 1 | Oracle OCF headroom | Bottleneck report |
| 2 | MBR calibration / candidates | exp15 |
| 3–4 | Sinkhorn / Bayesian assign | exp12 best T2 |
| 5–6 | Ridge / RRR contour | exp11 T1 |
| 7–8 | Encoding likelihood + fuse | exp13 |
| 9 | Distillation | exp14 T3 |
| 10 | Temporal ablations | exp16 |
| 11 | Cross-session (if allowed) | exp17 diag |
| 12 | Stroke dict | exp18 |
| 13–14 | Fusion + Gate15 package | Qualified zip (no submit until unlock) |
