# DS audit report — public LB 24.86 → 35.72

**Competition:** [SiClink Mouse Visual Reconstruction BCI Challenge](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge)  
**Team:** Moran Zavdi · **Audit snapshot:** 2026-11-29  
**Audience:** Data scientist / reviewer with **no prior chat or campaign context**  
**Companion canvas (IDE):** `lb-24-to-35-audit.canvas.tsx`

---

## One-paragraph verdict

The team’s prior live best (**24.86483**) came from improving **Task-2** assignment with Sinkhorn while freezing Task1/Task3 to an older inductive package (`exp05`). The jump to **35.71766** is **not** an incremental tweak of that stack: it is a full port of a **public** Kaggle notebook that reframes the problem as **crisp glyph identification** (RBF KRR encoding → Poisson likelihood → Hungarian assignment). That port was packaged as `submissions/exp28_krr_baseline_35p72/` and submitted as Kaggle **ref 59123011**, matching the notebook’s claimed score exactly. Subsequent Stage-1/2/2B levers did **not** clear promotion gates and were **not** submitted.

| | Score |
|---|---:|
| PIN0 public LB (`exp16_rc5_sk_s2`) | **24.86483** |
| M0 public LB (`exp28_krr_baseline_35p72`) | **35.71766** |
| Absolute Δ | **+10.85283** |
| M0 local CV equal-mean (surrogate) | **34.167** |

---

## 1. Competition context (needed to read scores)

**Goal:** From mouse visual-cortex spike counts, emit a **64×64** grayscale Chinese-character PNG per test sample.

**Metric — OCF (Oriented Contour Fidelity), 0–100:**

1. PNG `uint8` → `/255`; GT binarize at **128**
2. Align ref: rot ±10°, trans ±2 px, smooth warp ≤2 px
3. Multi-scale σ ∈ {1,2,4}; orientations 0/45/90/135°
4. Score = overlap / union contour energy

**Final score** (equal task weights — **not** N-weighted):

\[
S_{\mathrm{final}} = (S_1 + S_2 + S_3) / 3
\]

All **30,200** test samples are **public** LB (no private holdout). Submit limit: **1 / team / UTC day**.

| Task | N | Set | Test block |
|---|---:|---|---|
| 1 | 2,720 | Open-set | Same 340 unseen characters every session; 20 trials/glyph |
| 2 | 5,496 | Closed-set | All 2,748 train characters once; new day (session 5); 4 trials |
| 3 | 21,984 | Closed-set | All 2,748 once per session × 4; 1 trial |

**Why crisp ID beats blurry reconstruction:** OCF compares oriented contours to binarized GT. Correct crisp glyph ≈100; wrong crisp ≈12; blurry averages often ≈0–4. The 35.7 notebook’s thesis is that the contest is **identification**, not generative reconstruction.

Canonical host text in-repo: `docs/evaluation.md`.

---

## 2. Glossary

| Term | Meaning here |
|---|---|
| OCF | Oriented Contour Fidelity (host metric) |
| Equal-mean / EM | \((S_1+S_2+S_3)/3\) |
| TRANSDUCTIVE | Team tag: may use unlabeled test-block structure (e.g. 1-to-1 assignment over a block) |
| Hungarian | Hard bipartite 1-to-1 match (`linear_sum_assignment`) |
| Sinkhorn / SK | Entropic soft assignment (τ=0.5 on 24.x Task2 path) |
| KRR | Kernel ridge regression: glyph features → expected spike rates |
| KEEP / KILL | Promotion: both folds Δ>0 and paired z≥2.5 vs matched control (PNG-parity preferred) |
| M0 / PIN0 | M0 = banked exp28 35.72 floor; PIN0 = prior live best exp16 24.86 |
| Gate15 | For packages claiming exp05 T3 anchor: bit-exact vs SHA `2f703a21…` |

Inductive vs TRANSDUCTIVE tagging: `docs/compliance.md`.

---

## 3. Public LB timeline (this team)

| Package | Public LB | UTC date | Kaggle ref |
|---|---:|---|---|
| exp05_inductive | 22.63617 | 2026-11-21 | 58677524 |
| exp08_transductive | 20.86957 | 2026-11-22 | 58738999 |
| exp10_mt_s2_sinkhorn | 24.32489 | 2026-11-26 | 58938457 |
| **exp16_rc5_sk_s2 (PIN0)** | **24.86483** | 2026-11-27 | **58985944** |
| **exp28_krr_baseline_35p72 (M0)** | **35.71766** | 2026-11-29 | **59123011** |

Source: Kaggle competitions submissions list for this team.

---

## 4. Path A — how the team reached ~24.86

Gains were **Task-2 only**. Task1/Task3 stayed locked to `exp05` bit-exact PNGs.

| Step | Package | Public LB | What changed |
|---|---|---:|---|
| 1 | `exp05_inductive` | 22.63617 | Inductive baseline; later Gate15 T1/T3 PNG anchor |
| 2 | `exp10_mt_s2_sinkhorn` | 24.32489 | Task2 = Entropic Sinkhorn τ=0.5; T1/T3 = exp05 |
| 3 | `exp16_rc5_sk_s2` | **24.86483** | Task2 = multiscale_v2 ⊕ rc5 (α=0.5) → Sinkhorn τ=0.5 → hybrid Exact-OCF MBR |

**PIN0 package facts** (`submissions/exp16_rc5_sk_s2/`):

- Tag: TRANSDUCTIVE  
- kaggle SHA256: `a01c8923d7f6bf2c9ff15ab68722426f6eced47ef73bb95f0f8db92399907ff5`  
- T1/T3 from `exp05_inductive` (anchor SHA `2f703a21…`)  
- Local KEEP vs `sinkhorn_only`: F0 Δ +2.515/+1.475; F1 Δ +0.942/+0.987; z 3.02/2.82  
- Gate15/16: PASS  

---

## 5. Path B — notebook that defines the 35.72 method

| Field | Value |
|---|---|
| Kaggle id | `mufasasimon/siclink-identify-don-t-generate-lb-35-717` |
| Title | SiClink \| Identify, don't generate \| LB 35.717 |
| Claimed LB | **35.71766** (notebook v2; this version embeds candidates, pixel-identical) |
| Local mirror | `runs/exp28_krr_assign/notebook_src/` |
| Repo port | `siclink/exp28_krr_assign/` |
| Package | `submissions/exp28_krr_baseline_35p72/` |

### 5.1 End-to-end algorithm

1. **Spike featurize** — 10 ms bins → 6 windows (40–60 … 170–250 ms).  
2. **Glyph features** — blurred ink 16×16 + oriented 2nd-deriv energy σ∈{1,2} × 4 angles; z-score on train.  
3. **RBF KRR** — median pairwise γ; λ=1; map 2,748 train glyphs → spike templates; also predict Task1 candidates.  
4. **Reliability** — held-out glyph split; weight = max(corr,0)^0.75.  
5. **Poisson LL + Hungarian** — block 1-to-1 assignment (not argmax).  
6. **Task recipes** — T3: n=1, own+pool; T2: emp blend w=0.25 + session-5 gain∈[0.25,4]; T1: 340 Noto candidates + Gauss–Seidel β=0.2.  
7. **Emit** — crisp glyph ×255 → mode-L PNG → base64 CSV in `kaggle_submission.zip`.

### 5.2 Notebook cell map

| Cells | Section |
|---|---|
| 0–1 | Title + thesis + imports |
| 2–3 | Load spikes / catalog / GT |
| 4–5 | glyph_features, RBF, krr, reliability, poisson_ll, assign |
| 6–7 | Decode both mice, all tasks |
| 8–9 | Write kaggle_submission.zip |
| 10 | Notes, licenses, credits |

### 5.3 Author ablation notes

**Helped:** Hungarian; session+pool mix; reliability weights; T2 gain; T1 joint refine.  
**Did not help:** blurry averages; shared image; MBR; whitened Gaussian LL; first CNN encoder.

### 5.4 External assets

| Asset | License | Role |
|---|---|---|
| Noto Sans CJK SC Regular | SIL OFL | 340 Task1 candidate bitmaps |
| table-of-general-standard-chinese-characters | MIT | Character list |

---

## 6. Side-by-side — what the jump changed

| Dimension | 24.x (PIN0) | 35.7 (M0) |
|---|---|---|
| Objective | Often reconstruct grayscale | Identify glyph; emit crisp {0,255} |
| Core model | Neural/MT + Sinkhorn on T2 | Glyph→spikes RBF KRR + Poisson |
| Assignment | Soft Sinkhorn (T2); T1/T3 frozen | Hard Hungarian on all tasks |
| Task1 bank | exp05 outputs | 340 Noto candidates |
| Compute | GPU-heavy history | CPU ~30–60s |
| Tag | TRANSDUCTIVE | TRANSDUCTIVE |
| Public LB | 24.86483 | **35.71766** |

**Why +10.85 is plausible:** PIN0 never upgraded Task1/Task3 quality past exp05. M0 re-solves all three tasks as block identification with OCF-aligned crisp outputs. Local CV already showed Task1 ~48; full-test LB confirmed the uplift.

---

## 7. Evidence an auditor should open

| Item | Score / claim | Path | Fingerprint |
|---|---|---|---|
| Prior best | 24.86483 | `submissions/exp16_rc5_sk_s2/` | ref 58985944 · sha a01c8923… |
| New best | 35.71766 | `submissions/exp28_krr_baseline_35p72/` | ref 59123011 · sha 5f8474d3… · 14/14 |
| Notebook | claimed 35.71766 | `runs/exp28_krr_assign/notebook_src/` | kernel id above |
| Port + CV | EM ≈34.17 | `siclink/exp28_krr_assign/`, `M0_SUMMARY.json` | `MILESTONE0_TABLE.md` |
| Post-floor R&D | no LB gain | `runs/exp28_krr_assign/` | STAGE* scoreboards, Codex reviews |

### M0 local CV (hybrid surrogate; not LB)

| Task mean | OCF |
|---|---:|
| T1 | 48.108 |
| T2 | 31.189 |
| T3 | 23.204 |
| Equal-mean | **34.167** |

---

## 8. After banking 35.72 — further climb?

**No promotable package above M0 was submitted.**

| Phase | Verdict | Note |
|---|---|---|
| Stage-1 P1–P5 | KILL | No dual-fold z≥2.5 |
| Stage-2 V1 ConvNeXt | KILL | T1 Δ>0; z short |
| Stage-2 V2 multi-kernel | INVALID KEEP | Codex FAIL_CRITICAL (T3 tune emp saw outer trial) |
| Stage-2B Pillar-1 | KILL | All 6 PNG slots failed z≥2.5 |

See `STAGE2B_SCOREBOARD.md`, `EXPERIMENT_LEDGER.jsonl`, `codex_reviews/review_cp3v2.md`.

---

## 9. Audit checklist

| Check | Status | Evidence |
|---|---|---|
| Score authenticity | **PASS** | ref 59123011 publicScore = 35.71766 |
| Package integrity | **PASS** | verifier 14/14; 30,200 rows; unique 340/2748/2748 |
| External assets documented | **PASS** | README + M0_SUMMARY |
| Method ≠ silent PIN0 tweak | **PASS** | Different algorithm family |
| Post-M0 climb on LB | **N/A** | Nothing else submitted |
| CP3 nested-hold for later levers | **OPEN** | Fixes in scripts; not re-audited PASS |
| Inductive purity | **TAGGED** | Both PIN0 and M0 = TRANSDUCTIVE |

---

## 10. Reproduce M0 (safe; no submit)

```bash
cd <repo>
COPYFILE_DISABLE=1 MPLBACKEND=Agg PYTHONPATH=. \
  python -u scripts/run_exp28_m0_baseline.py --skip-cv
PYTHONPATH=. python scripts/verify_kaggle_package.py \
  --dir submissions/exp28_krr_baseline_35p72
```

Do **not** overwrite `submissions/exp28_krr_baseline_35p72/`.  
`ALLOW_KAGGLE_SUBMIT=False` unless explicitly unlocked.

---

## 11. Document index

| Path | Use when |
|---|---|
| `docs/evaluation.md` | Host OCF + aggregation |
| `docs/compliance.md` | Rules; TRANSDUCTIVE tag |
| `docs/submission.md` | Packaging + Gate15/16 |
| `submissions/exp16_rc5_sk_s2/README.md` | PIN0 recipe |
| `submissions/exp28_krr_baseline_35p72/README.md` | M0 + submit ref |
| `runs/exp28_krr_assign/MILESTONE0_TABLE.md` | Banked CV |
| `runs/exp28_krr_assign/notebook_src/*.ipynb` | Upstream notebook |
| `runs/exp28_krr_assign/STAGE2B_SCOREBOARD.md` | Post-floor STOP |
| `runs/exp28_krr_assign/codex_reviews/review_cp3v2.md` | Latest Codex FAIL_CRITICAL |

---

*End of audit report. Does not redistribute competition data. Does not authorize Kaggle submit.*
