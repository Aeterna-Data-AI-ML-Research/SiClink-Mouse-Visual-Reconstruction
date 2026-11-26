# SiClink BCI — Project Audit Report

| Field | Value |
|---|---|
| Competition | [SiClink Mouse Visual Reconstruction BCI](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge) |
| Report date | **2026-11-26** |
| Repo | `/Volumes/pics/kaggle/SiClink/Untitled` |
| Audience | Internal audit / onboarding / postmortem |
| Current best public LB | **24.32489** (`exp10_mt_s2_sinkhorn`, ref 58938457) |
| Previous champion LB | **22.63617** (`exp05_inductive`, SHA `2f703a21…`) |
| Deadline | 2027-01-20 10:00 UTC · 1 submit / team / UTC day |

---

## 1. Goal

Reconstruct **64×64** white-on-black Chinese-character glyphs from mouse visual-cortex spike trains (0–250 ms, 30 kHz).

**Metric:** Oriented Contour Fidelity (OCF, 0–100). Host pipeline: PNG `/255`, GT binarize at 128, small align (rot ±10°, trans ±2 px), multi-scale σ∈{1,2,4} × 4 orientations. Final score = **equal mean of Task1/2/3** (not N-weighted). All 30,200 test rows are public LB (no private holdout).

| Task | Generalization | Trials | N |
|---|---|---:|---:|
| T1 | Unseen glyphs, same sessions | ≤20 | 2,720 |
| T2 | Seen glyphs, **cross-day** session5 | ≤4 | 5,496 |
| T3 | Seen glyphs, **single trial** | 1 | 21,984 |

**Repo operating constraints:** `ALLOW_KAGGLE_SUBMIT=False` until explicit unlock; `$0` cloud until Mac MPS gate clears; never fork official OCF; Gate15 vs `exp05` (`2f703a21…`) mandatory before upload; tag `TRANSDUCTIVE` methods in compliance docs.

---

## 2. What we built (system)

### Stack
- Official data via `src.dataloader.load_dataset` / `data/official_dataset/`
- Features: multiscale Anscombe + rank-gauss / soft-clip + Ledoit–Wolf whitening (`siclink/whitened_features.py`)
- Core decoder: residual adapter + 3-view blend (RG adapter / CZ adapter / LDA) → CSLS (`prepare_Zi` hub = batch column means) → soft/Exact-OCF MBR on `hybrid_exact_ocf_2748.npz`
- Validation: 2-fold session holdout; full Val-S1=340, Val-S2=2408, Val-S3=7224 per mouse; paired bootstrap z (`siclink/paired_gate.py`)
- Packaging: PNG zip → untouched `convert_to_kaggle.py` → `kaggle_submission.zip` only
- Gates: 14/14 format + Gate15 anchor proximity + Gate16 anti-hubness

### Experiment lineage (high level)
`exp00–03` inductive baselines → `exp05` live champion → `exp06–09` overnight / Exact-OCF / S3 hybrid → `exp10` multi-trial arm_replace → recovery (`s2only`, `s2_sinkhorn`) → Engine1/2 + Sinkhorn-EM / H2/H4 probes.

---

## 3. What we did (recent arc, Nov 21–26)

| Date (UTC) | Action | Outcome |
|---|---|---|
| Nov 21 | Submit `exp05_inductive` | **LB 22.636** — team floor / Gate15 anchor |
| Nov 22 | `exp08` transductive fuse | LB 20.87 (regression) |
| Nov 23 | Bad / incomplete submit | LB 12.94 |
| Nov 24 | Re-confirm exp05 via notebook | LB 22.636 |
| Nov 25 | `exp10_mt_arm_replace` (MT S1/S2 + **exp09 S3**) | **LB 16.16 collapse** |
| Nov 25–26 | Forensic: S3 mice1 ~11 OCF; CSLS hub mismatch; Gate15 fail on T1 when S1 changed | Locked recovery path |
| Nov 26 | Package `exp10_mt_v2` / `exp10_mt_s2only` (exp05 T1+T3 + MT T2) | Gate15 pass locally |
| Nov 26 | Engine1 S1 flow matching | **KILL** (~16 OCF vs ~20 floor) |
| Nov 26 | Engine2 Spike-CLIP | **KILL** (best fuse S2 ~22.1 vs exp03 ~25) |
| Nov 26 | Task1 cross-session forensic | Sessions = same glyph set, shuffled; ISI within-trial ~14% |
| Nov 26 | TRANSDUCTIVE Sinkhorn τ=0.5 on Val-S2 | CV Δ_S2 ≈ **+2.4** OCF; S3 flat/neg |
| Nov 26 | Package + submit `exp10_mt_s2_sinkhorn` | Gate15 **PASS**; **LB 24.325** (+1.69 vs exp05) |
| Nov 26 | H4 noise-PC + leak-free H2 on Val-S3 | **All KILL**; noleak unit test **PASS** |
| Nov 26 | Sinkhorn-EM Procrustes / CORAL on Val-S2 | **All KILL** vs sinkhorn_only |

---

## 4. What worked

### 4.1 Live LB wins
1. **`exp05_inductive` (22.636)** — stable inductive 3-view + MBR floor; still the Gate15 bit-exact anchor for T1/T3.
2. **`exp10_mt_s2_sinkhorn` (24.325)** — best current score.
   - Bit-exact `exp05` Task1 + Task3 (Gate15 identical=1.0 / OCF=100).
   - Task2: exp10 MT fused logits → **Entropic Sinkhorn-Knopp (τ=0.5, 20 iters)** per mouse 2748×2748 → Exact-OCF soft-MBR.
   - Closed-set diversity healthy (unique glyphs ≫1000; max freq ≪2.5%).

### 4.2 Local methodology that held up
- **PNG-parity OCF** (`eval_ocf_uint8` / `pred/255` + `gt≥128`) before any package.
- **`prepare_Zi` hub = `Zi0.mean(0)`** (Task#7 CV parity) — mismatch with train-MT hub contributed to exp10 collapse forensics.
- **Full-fold gates** (no `n≤400` proxies) + **paired per-sample bootstrap z**.
- **Gate15/16 as hard pre-submit** — would have blocked the exp10+exp09 S3 disaster.
- **Leak-free H2 API** (`_session_shrink_query_logits` takes no query labels) + unit test **PASS**.
- **S2-only splice pattern**: change one task at a time; keep exp05 T1/T3 frozen.

### 4.3 Useful diagnostics
- Task1 sessions share the same unseen glyph set (shuffled) — limits “cross-session compositionality” claims.
- Sinkhorn on square closed-set blocks (T2/Val-S2) is a real lever; same recipe does **not** help Val-S3 when sessions are scored as separate 2408 blocks.

---

## 5. What did not work

| Attempt | Why it failed / evidence |
|---|---|
| **`exp10_mt_arm_replace` + exp09 S3** | LB **16.16**. Root causes: toxic S3/mice1 (~11 OCF), soft-hub / prepare_Zi drift vs CV, Gate15 T1 fail when S1 also replaced. |
| **exp09 S3 hybrid as default S3** | Permanently banned for splice; only bit-exact exp05 S3 allowed in recovery packages. |
| **Engine1 S1 flow matching** | KILL: ~16.0 OCF vs exp03 floor ~19.9 (mice1 Fold-0). |
| **Engine2 Spike-CLIP** | KILL: best fuse S2 OCF ~22.1 (Δ≈−3 vs exp03). |
| **H4 noise-PC (k∈{2,4}) on Val-S3** | Δ≈0 to −0.05; KILL (needs Δ≥+0.30, z≥2.5, both folds >0). |
| **H2 in-session shrink (λ∈{0.25,0.5,0.75}) leak-free** | Slightly **hurts** S3 (−0.03 to −0.11); KILL. |
| **h4_plus_h2** | Skipped — neither arm beat base on Fold-0. |
| **Sinkhorn-EM Procrustes** (p_frac/α grid) | **Hurts** vs sinkhorn_only (Δ≈−2.2 to −3.0); KILL. |
| **CORAL + Sinkhorn** | Large regression (Δ≈−7.5 to −8.0); KILL. |
| **Unit-reliability mask + Sinkhorn** | Weaker than Sinkhorn alone; mice1 Fold-1 Δ&lt;0. |
| **Optimizing Task3 volume alone** | Violates equal-mean; historically produced false confidence (exp09). |
| **Cloud R&D without MPS gate** | Hard-blocked by repo anti-waste contract. |

---

## 6. Current standing (2026-11-26)

| Package | Role | Public LB | Notes |
|---|---|---|---|
| `exp05_inductive` | Anchor / T1+T3 source | 22.636 | SHA `2f703a21…` |
| `exp10_mt_s2only` | Inductive MT Task2 splice | (not submitted this UTC) | Gate15 ready earlier |
| **`exp10_mt_s2_sinkhorn`** | **Current best** | **24.325** | TRANSDUCTIVE Task2; SHA `f9ecac63…` |
| `exp10_mt_arm_replace` | Failed | 16.163 | Do not revive as-is |
| `exp10_recovered` | Fallback = exp05 | — | Safety net |

**Implied lift math (local):** Sinkhorn Val-S2 CV suggested Δ_EM≈+0.79 if spliced onto s2only; live LB moved **+1.69** vs exp05 (full public equal-mean) — consistent with a large Task2 gain while T1/T3 stayed exp05.

**Quota:** 0 submits remaining for 2026-11-26 UTC after Sinkhorn upload.

---

## 7. Risks & compliance

1. **`TRANSDUCTIVE` Task2** (Sinkhorn over the full 2748×2748 test block) is tagged per `docs/compliance.md`. Rules do not clearly ban unlabeled-test use; still keep inductive baselines separate and document every upload.
2. **One submit / UTC day** — next iterative package must clear Gate15 *before* unlock.
3. **Do not touch** frozen dirs when probing: `submissions/exp05_inductive/`, `exp10_mt_s2_sinkhorn/` (and previously s2only) unless explicitly packaging a successor.
4. **Equal-mean trap:** Task3 has 21,984 rows but only 1/3 of the score — local CV must report S1/S2/S3 separately.
5. **Metric forks:** never edit `sources/**/ocf*`.

---

## 8. Recommendations (next)

1. **Hold** `exp10_mt_s2_sinkhorn` as LB champion; do not undo Sinkhorn T2 without a KEEP gate vs this package.
2. **Next inductive S3 lever** must beat full-fold base with Δ≥+0.30, z≥2.5, both folds &gt;0 — H2/H4 as tested are exhausted.
3. **Task1** remains the open inductive gap (unseen glyphs); Engine1/2 failed — prefer stroke/compositional or stronger open-set heads with full-fold proof before package.
4. Any new T2 idea must beat **`sinkhorn_only`**, not the old inductive CSLS baseline (Procrustes/CORAL already lost that comparison).
5. Keep Gate15 mandatory; keep `ALLOW_KAGGLE_SUBMIT=False` between unlocks.

---

## 9. Artifact map

| Path | Purpose |
|---|---|
| `docs/evaluation.md`, `AGENTS.md` | Host metric / agent canon |
| `docs/compliance.md` | TRANSDUCTIVE tagging |
| `submissions/exp05_inductive/` | LB 22.636 anchor |
| `submissions/exp10_mt_s2_sinkhorn/` | LB 24.325 current best |
| `runs/transductive_sinkhorn_rel/` | Sinkhorn τ grid CV |
| `runs/transductive_sinkhorn_em_s2/` | Procrustes/CORAL KILL |
| `runs/s3_h4_h2_noleak/` | S3 H4/H2 KILL + noleak PASS |
| `runs/engine1_s1_flow/`, `runs/engine2_spike_clip/` | Neural R&D KILL |
| `scripts/package_exp10_mt_s2_sinkhorn.py` | Repro package |
| `scripts/verify_gate15_anchor.py` | Mandatory pre-submit |

---

## 10. One-line verdict

**Goal:** spike→glyph OCF equal-mean. **Best live result:** TRANSDUCTIVE Sinkhorn on Task2 over a frozen exp05 T1/T3 backbone (**24.33 LB**). **Biggest failure:** MT+exp09 S3 package (**16.16**). **Dead ends this week:** Engine1/2, H2/H4 S3, Sinkhorn-EM / CORAL. **Process that saved us:** bit-exact exp05 T1/T3 + Gate15 + full-fold paired gates.
