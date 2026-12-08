# DS audit — how we got to ~45+ (live **47.89**)

**Competition:** [SiClink Mouse Visual Reconstruction BCI Challenge](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge)  
**Audit date:** 2026-12-08 · **Live public LB:** **47.89296** (#23) · **#1:** 59.61625 (−11.72 LB)  
**Shipped package:** `submissions/exp121_candidate` (SHA `6ebc8607…`)  
**Submit gate:** `ALLOW_KAGGLE_SUBMIT=False`  
**Audience:** DS / reviewer — standalone; no chat context required  

Companion status: `docs/research_status_lb4789.md` · Earlier climb slice: `reports/lb_24_to_35_ds_audit.md`

---

## One-paragraph verdict

Today’s live score is **~47.89**, not a generative reconstruction win. The climb has three real jumps: (1) **Sinkhorn/assignment** on Task2 to ~24.9 while freezing weak T1/T3; (2) the **“identify, don’t generate”** KRR→Poisson→Hungarian port to **35.72**; (3) replacing each task with the current **primary-evidence stacks** — T1 Arm_B_iso/refine (~60+ local), T2_1 view+time+match + EXP122B LDA (~35–40 local fused), T3 exp69 Retriever + exp70 union rerank (~22.5 Exact) — which banked **47.66** then **+0.23 LB** from T2-only LDA fusion to **47.89**. Everything tried after EXP121 (identifiers, shortlists, NB/IFR/ON–OFF/SSL/twin, overnight 163–164) has **failed locked gates**. Shipped stack stands.

| Anchor | Public LB | Package |
|---|---:|---|
| Early inductive | 22.63617 | `exp05_inductive` |
| Sinkhorn T2 peak | 24.86483 | `exp16_rc5_sk_s2` |
| Identify notebook | **35.71766** | `exp28_krr_baseline_35p72` |
| Pre-LDA floor | **47.66162** | `exp100_safe_floor` |
| **Live (today)** | **47.89296** | `exp121_candidate` |

Equal-mean metric: \(S=(S_1+S_2+S_3)/3\) (not N-weighted). All 30,200 samples are public LB.

---

## 1. What the score is made of (live stack)

Verified local CV on champion record (`runs/autoresearch/CHAMPION.json`):

| Task | Engine (do not casually rewrite) | Approx local / fold ref | Live role |
|---|---|---:|---|
| **T1** | exp85 / exp100_safe **Arm_B_iso** L79 + util + refine | ~60.4 (f4/f5 mean) | Byte-identical 47.66→47.89 |
| **T2** | **T2_1** `L_base` @ τ≈0.17 + **EXP122B** LDA fusion | CV 33.33→**34.90** (Δ+1.57, z=9.25) | **Only** slot changed 47.66→47.89 |
| **T3** | exp69 contrastive Retriever + **exp70** union LR rerank | Exact ≈**22.52** | Byte-identical 47.66→47.89 |

**T2_1 anatomy (load-bearing):**

`L_base = add_evidence(add_evidence(l_view, l_time, 0.75), match, 0.15)`

1. `l_view` — hooked Anscombe / Poisson-style view LL  
2. `l_time` — GEVP temporal filters (`γ_krr=0.96`)  
3. `match` — exp91 matcher embed cosine on 4-bin neural features  

**EXP122B:** `L = T2_1 + γ1·ẑ_metric + γ2·ẑ_lda` with inner-LODO γ/τ locks (γ2 hits ceiling on some folds).

**T3 gallery recipe:** 4-window Anscombe features; gallery `0.5*same_day + 0.5*shared`; hard-neg CE Retriever (≥300k); util decode (exp43-corrected).

Byte-diff 47.66→47.89: T1 0% / T3 0% / T2 ~30–41% PNG rows changed → **+0.231 LB** from T2 LDA alone.

---

## 2. Public LB ladder (what actually moved the needle)

| Step | Public LB | Δ vs prior | What worked |
|---|---:|---:|---|
| A. `exp05_inductive` | 22.64 | — | Inductive baseline; later PNG anchor |
| B. Sinkhorn T2 (`exp10`→`exp16`) | **24.86** | +~2.2 | Entropic assignment + RC5/multiscale on **T2 only**; T1/T3 frozen |
| C. KRR identify port (`exp28`) | **35.72** | **+10.85** | Reframe as crisp glyph ID (RBF KRR → Poisson → Hungarian); all three tasks |
| D. Native stacks → `exp100_safe` | **47.66** | **+~12** | T1 Arm_B_iso/refine; T2_1 evidence fusion; T3 exp69/70 retrieval+rerank |
| E. `exp121` = +EXP122B on T2 | **47.89** | **+0.23** | Cross-day LDA / metric residual fusion into T2_1 |

### Why “identify ≫ generate”

OCF scores oriented contours vs binarized GT. Correct crisp glyph ≈100; wrong crisp ≈12; blurry averages often ≈0–4. Pixel DDPM / soft reconstructions systematically under-score. That thesis unlocked the 24→35 jump and still governs the 47.x stack.

---

## 3. What worked (KEEP / shipped)

| Lever | Task | Why it stuck |
|---|---|---|
| Crisp ID + block assignment (Hungarian / Sinkhorn family) | All / T2 | Contour metric alignment |
| View + time + match **primary** evidence (`T2_1`) | T2 | Ablation: dropping any term **hurts** (exp147) |
| EXP122B LDA / metric fusion | T2 | Dual-fold CV Δ+1.57, z=9.25; live +0.23 LB |
| Cross-day gallery smear `0.5 day + 0.5 shared` | T3 | Load-bearing vs clean bijection metrics |
| Contrastive Retriever + union LR rerank (exp69/70) | T3 | Beats standalone neural ~19–21 |
| Arm_B_iso + util + refine (exp85/100) | T1 | Strong open-set relative to T2/T3 hole |
| Locked protocol (inner LODO → one outer; Δ≥0.30, z≥2.5, mouse floor) | Process | Stopped false promotions (exp148/156/157 near-misses) |
| PNG-parity OCF + equal-mean (not N-weighted) | Process | Matches host Evaluation |

---

## 4. What did **not** work (KILL / not promoted)

Grouped; full table in `docs/research_status_lb4789.md`.

### Representation / e2e nets
| Family | Result |
|---|---|
| Pixel conditional DDPM (solo S1) | **DEAD END** — medoid ~9; hybrid ≈ old floor |
| ConvNeXt e2e, Spike2Vis, HGRM/DwiseNeuro | **KILL** — representation / SCALE / FEV wall |
| Forward-V1 as identifier (solo / twin synth) | **KILL** or **KILL_OUTER** (z 2.21 < 2.5) |

### Post-hoc shortlist / rerank on frozen P
| Family | Result |
|---|---|
| T2 confusion / visual / Gauss / cross-mouse / oracle-imitate shortlists (exp137–141) | **KILL** — cannot beat MBR despite oracle@20 ≈73 Exact |
| T3 Sinkhorn bijection, matcher fuse, LDA fuse, ECOC, listwise, confusion LR (exp132–136, 153) | **KILL** |
| T3 EXP145/146 reranker swap | **KILL** — fold0 +0.045 ≪ gate |

**Structural finding:** T2 selection ceiling — GT in top-20 often, but every post-hoc model on frozen logits fails. Need **better primary likelihoods**, not another reranker.

### Primary-likelihood / identifier injects (post-121)
| Exp | Verdict | Headline |
|---|---|---|
| 151–155 identifiers (ridge, contrastive, RBF, kNN, CCA, whitened Gauss) | KILL inner | All α>0 hurt or ~0 |
| 154 NB view | KILL | −0.045 |
| 157 timing / uncertainty gate | KILL inner | ≤0 |
| 157a / 158 twin synthetic | NOT PROMOTED | Outer z miss / inner < +0.10 |
| 159 IFR exp kernels | KILL | α*=0 |
| 160 ON/OFF ink split | KILL | ≤ unsigned control |
| 161 factor-variance view | KILL | α*=0; large negatives |
| 162 temporal SSL match | KILL | α*=0 |
| 163 T3 count-LL (overnight) | KILL | α*=0; −0.07…−0.32 |
| 164 T2 multiscale GEVP (overnight) | KILL | α*=0; blends hurt |
| 156 decoder τ×top-K | NOT PROMOTED | f0 pass, f1 null |
| 148 per-mouse (γ2,τ) | KILL | f0 pass, f1 mice2 −2 |
| 149c T1 util shrinkage | KILL outer | +0.22–0.26 < +0.30 |

### Process / compliance bans (still active)
- `hybrid_S` / Dead End #15 — never for gates or packaging  
- No cloud until Mac MPS solo beats `CHAMPION.json` by ≥+0.5  
- No full refit/pack until 2-fold Δ≥+0.30 and z≥2.5  
- Do not re-tune exp157(a) on its consumed outer day  

---

## 5. Where the remaining gap is

| Task | Live / fold ref | Hole vs equal-mean |
|---|---:|---|
| T3 | ~22.5 Exact | **Largest** — need primary retrieval/likelihood, not shortlist LR |
| T2 | ~35–40 fused CV | γ2 already ceiling on folds; identifier family exhausted |
| T1 | ~60 local | Protect refine; open-set regressions common |

Gap to #1: **−11.72 LB** ≈ **−35.2** combined task OCF. A +0.30 single-task CV lift is only **+0.10** equal-mean.

---

## 6. 2026-12-08 overnight (deep slate) — score impact

| Exp | Verdict | Score impact |
|---|---|---|
| EXP163 T3 day-conditioned count LL | `KILL_INNER` α*=0 | **None** |
| EXP164 T2 multiscale GEVP | `KILL_INNER` α*=0 | **None** |
| EXP165 T3 full-gallery Retriever | crashed (fixed; not a promoted gain) | **None yet** |

**No LB increase today.** Shipped EXP121 / 47.89296 unchanged. No packaging.

---

## 7. DS checklist (how to read future claims)

1. Report **per-task** Exact PNG OCF and equal-mean — never N-weight Task3.  
2. Inner LODO select **before** opening outer; one outer read; no re-tune.  
3. Gates: mean Δ≥**+0.30**, worst mouse ≥**−0.15**, paired z≥**2.5**, both folds.  
4. Prefer additive primary evidence on T2_1 / exp70 — not frozen-P rerankers.  
5. Assert full fold sizes and ≥300k params when claiming neural arms.  
6. Live LB only moves on uploaded `kaggle_submission.zip` after unlock.

---

## 8. Pointers

| Doc / artifact | Use |
|---|---|
| `docs/research_status_lb4789.md` | Live engines + full kill ladder |
| `reports/lb_24_to_35_ds_audit.md` | Detailed 24.86→35.72 notebook port |
| `runs/audit_4789/REPORT_audit_4789.json` | 47.66→47.89 re-anchor byte audit |
| `runs/autoresearch/CHAMPION.json` | Canonical live package + CV floors |
| `docs/evaluation.md` | Host OCF / aggregation canon |
