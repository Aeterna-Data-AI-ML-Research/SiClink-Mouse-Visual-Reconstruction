# Research status — live LB 47.89 ladder

**As of 2026-12-07.** Equal-mean OCF; `ALLOW_KAGGLE_SUBMIT=False` until unlock.  
Compliance: tag inductive vs **transductive** arms separately (`docs/compliance.md`).  
Session notes: `reports/research_state_2026-12-07.md` (exp154–157 + literature coverage).

## Live anchor

| Slot | Value |
|---|---|
| Public LB (live) | **48.14393** (EXP192, 2026-12-10, ref 59626124) |
| #1 Public LB | **59.61625** |
| Gap | **−11.723** LB ≈ **−35.17** combined OCF |
| Submit gate | `ALLOW_KAGGLE_SUBMIT=False` |

Shipped package lineage: **EXP121** (`exp100_safe` T1 + T2_1+EXP122B T2 + exp70 T3) → EXP168 T2 self-training → **EXP192** = EXP168 + EXP182 LDA self-training + test-day window-shift TTA (live, notebook v9). Do not mix dead-end arms into the live zip without a dual-fold gate.

## Winning engines (do not casually rewrite)

| Task | Engine | Fold-0 Exact PNG (ref) | Source |
|---|---|---:|---|
| T1 | exp85 / exp100_safe L79 + util + refine | ~high 60s local CV f4 | `scripts/run_exp85_*`, `siclink/exp100_safe/` |
| T2 | **T2_1** `L_base` @ τ=0.17 | **38.98** (m1≈46.44, m2≈31.53) | `scripts/run_exp121_phase0.py` `part_t2` |
| T2 boost | **EXP122B** LDA fusion `L=T2_1+γ1·ẑ_metric+γ2·ẑ_lda` | Fold-0 fused ≈**40.28** | `scripts/run_exp122b_lda_fusion.py` |
| T3 | **exp69** contrastive + **exp70** union LR rerank | **22.520** (m1=24.380, m2=20.659); Ref_exp69≈22.153 | `scripts/exp69_contrastive_retrieval.py`, `scripts/exp70_union_reranker.py` |

### T2_1 `L_base` anatomy (locked)

`L_base = add_evidence(add_evidence(l_view, l_time, 0.75), match, 0.15)`

1. `l_view` — hooked Anscombe view LL (S1 β, dead_p0.25 on target day)
2. `l_time` — t2 GEVP `score_time_gamma` (γ_krr=0.96)
3. `match` — exp91 matcher embed cosine on 4-bin `neural_features4`

### EXP122B γ2 locks (inner LODO; ceiling = `G2[-1]=1.0`)

| fold | γ1* | γ2* | τ* | γ2 ceiling? |
|---|---:|---:|---:|---|
| f0 | 0.35 | 0.5 | 0.24 | no |
| f1 | 0.35 | **1.0** | 0.17 | **yes** |
| f2 | 0.35 | 0.75 | 0.17 | no |
| f3 | 0.5 | **1.0** | 0.17 | **yes** |

10·U features: Y9 (9 bins)×√w + 1 ISI/burst (`build_x10`).  
`Σ = Σ_within/R + Σ_day_drift` then ridge mix (`Cfg` in `run_exp122_t2_crossday.py`).

### exp69 gallery recipe (T3 lift)

- `neural_features`: 4 windows → √(c+⅜) (`scripts/exp66_visual_retrieval.py`)
- Gallery: **`0.5*same_day + 0.5*shared`** cross-day smear (`episodes`)
- `train_model`: LORO hard-neg CE on Retriever (≥300k params)
- Decode: `posterior` @ util (exp43-corrected for T3)

## Post-121 kill / audit ladder (local MPS/CPU)

| Exp | Hypothesis | Verdict | Headline |
|---|---|---|---|
| exp121 T3 boost | residual boost on exp70 | **KILL** | standalone Exact ≈19.37 ≪ 22.52 |
| exp123 fullbank twin | GenCE twin vs KRR | **KILL** | twin Exact T3 ≈20.23; fused still &lt; exp70 |
| exp124–125 TL finals | various T1/openbank TL | kill / no LB lift | see `runs/exp124*`, `runs/exp125*` |
| exp126 ConvNeXt e2e | pretrained vision | **KILL** | representation gate fail |
| exp127 T3 cross-neural | multi-kernel LOGO | **KILL** | below exp70 |
| exp128 gaze drift | audit | audit-only | — |
| exp129 Spike2Vis | spike→vision | **KILL** | no SCALE gate |
| exp130 cross-unit align | LOO neural align | **ORACLE_CEILING_KILL** | oracle ≪ T2_1 |
| exp131 HGRM / DwiseNeuro | matched-Y9 FEV | **REPRESENTATION_WALL_KILL** | ≈KRR FEV, no runaway |
| exp132 bijection Sinkhorn T3 | clean-room 2408×2408 log-Sinkhorn metric | **KILL** | util C≈19.18 / B≈18.77; Exact B≈19.42 ≪ 22.52 |
| exp133 matcher→T3 fuse | exp91 match@0.15 into view+time+Retriever | **KILL** | Exact 22.480 vs ctrl 22.508 |
| exp134 10U LDA→T3 | Σ_day_drift LDA into T3 stack | **KILL** | γ*=0 both mice; fuse≡ctrl |
| exp135 Y9 ECOC forest | soft hierarchical binary LDA forest | **KILL** | Exact 19.34; R@20≈0.12 = Y9 centroid ceiling ≪ exp70 0.28 |
| exp136 T3 confusion rerank | view+time C + session-LOSO LR shortlist | **KILL** | Δ+0.11 vs arch70; z=1.8; ablate fail |
| exp137 T2 confusion rerank | inner-LODO C + nested LR on T2_1 | **KILL** | Exact 38.33 vs T2_1 38.98 (**hurts**) |
| exp138 T2 visual shortlist | ridge Y9→ink cos among top-20 | **KILL** | vis Exact ~23; gate still −0.50 vs T2_1 |
| exp139 T2 Gauss shortlist | PCA64+LW LL re-score top-20 | **KILL** | mix 31.67 ≪ 38.98 |
| exp140 T2 cross-mouse C | mice1 C → mice2 shortlist (and vice versa) | **KILL** | Δ−0.06 |
| exp141 T2 oracle-imitate | train to util-best among top-20 | **KILL** | Δ−0.09; features cannot recover oracle picks |
| exp146 T3 reranker with EXP145 posterior | full swap A / feature-only D on shipped exp70 | **KILL** | fold0 A−S +0.045 (CI −0.07…+0.16); fold1 not run; `runs/exp146_reranker_oof_swap/` |
| exp147 T2 evidence-term ablation | drop time / match / both on T2_1 anchor | **KILL** | every removal hurts exact OCF (f0 m1 −5.06/−1.41; m2 −2.86/−0.43); `runs/exp147_t2_term_ablation/REPORT.json` |
| exp148 T2 per-mouse (g2, tau) | inner-LODO selection of LDA weight/temp per mouse | **KILL** | f0 +1.03 PASS, f1 −1.02 KILL (mice2 −2.03); `runs/exp148_t2_per_mouse_lda/CLOSURE.md` |
| exp151 T2 ridge identifier | 2408-class one-hot ridge fused into shipped T2 (shared alpha) | **KILL (inner)** | inner gain −0.50 / −1.87 / −4.15 for alpha 0.1 / 0.25 / 0.5; `runs/exp151_t2_ridge_identifier/f0/CLOSURE.md` |
| exp152 A contrastive dual tower | T2 episode retriever fused into shipped T2 | **KILL (inner)** | inner gain −0.23 / −1.11 / −3.14; `runs/exp152_t2_identifiers/f0/CLOSURE.md` |
| exp152 B RBF KRR on ink | kernel ridge identifier fused into shipped T2 | **KILL (inner)** | inner gain −0.89 / −3.15 / −6.41; `runs/exp152_t2_identifiers/f0/CLOSURE.md` |
| exp152 D cosine kNN | max-over-fit-days cosine identifier | **KILL (inner)** | inner gain −0.05 / −0.57 / −2.06; `runs/exp152_t2_identifiers/f0/CLOSURE.md` |
| exp152 E CCA | CCA (k 32, reg 1e-2) identifier | **KILL (inner)** | inner gain −0.41 / −1.43 / −3.49; `runs/exp152_t2_identifiers/f0/CLOSURE.md` |
| exp152 C stacked ensemble | stack of identifiers | **not run** | no identifier had positive inner signal to stack |
| exp153 T3 listwise top-200 shortlist | exp69 encoder, round-1 masked softmax over each query's top-200 of OOF blend | **KILL** | mice1 f0 23.845 vs shipped 24.38 (delta -0.535; gate +0.50); `runs/exp153_t3_shortlist_listwise/CLOSURE.md` |
| exp154 T2 view term, NB count likelihood | swap Poisson `gain_ll` for NB with per-cell training dispersion in shipped `hooked_view` (session=None) | **KILL (fold 0)** | fold-0 mean gain -0.045 (mice1 -0.050, mice2 -0.040) vs +0.30 gate; training dispersion at Poisson level; earlier -1.87 / -2.91 runs were kernel bugs (invalid); `runs/exp154_t2_nb_view/CLOSURE.md` |
| exp156 T2 decoder selection (tau x top-K restricted MBR) | decode-only change on shipped T2_1 fused L; inner-selected tau 0.24, K=20 | **NOT PROMOTED → LB REVERT** (fold 0 pass, fold 1 inner null; one-change A/B 2026-12-08 LB 47.67690, Δ −0.216, T2 Δ −0.65) | fold 0: inner +0.121 (noisy surface), outer +1.119 (mice1 +1.455, mice2 +0.782), bootstrap z 5.35; fold 1: shipped decode is inner best (gain 0), no outer read; `runs/exp156_t2_decoder_select/CLOSURE.md` |
| exp155 T2 whitened shrinkage Gaussian identifier | exp13-style shrinkage Gaussian on PCA-whitened EXP151 features, added as alpha term to shipped T2 | **KILL (inner)** | inner mean gain -0.041 / -0.577 / -1.664 at alpha 0.1 / 0.25 / 0.5; standalone top-1 0.3-1.4%; `runs/exp155_t2_whitened_gauss/f0/CLOSURE.md` |
| exp157(a) T2 forward-twin synthetic pairs | ForwardV1Real twin (1.24M params, 40 ep, weak fit loss 1.00→0.97) generates k synthetic days for the whitened Gaussian identifier | **NOT PROMOTED (KILL_OUTER, fold 0)** | inner best k1 alpha 0.10 gain +0.002 (≈0); outer mice1 +0.557, mice2 +0.394, mean +0.476 (passes +0.30), paired z 2.21 < 2.5; outer read consumed, no re-tune; `runs/exp157_t2_next_three/twin/f0/CLOSURE.md` |
| exp157(b) T2 uncertainty-gated identifier | sigmoid(a+b·z) gate on standardized shipped posterior entropy multiplies the exp155 identifier term | **KILL (inner, fold 0)** | best gate (-1,1) alpha 0.25 gain -0.001; ungated alpha 0.1 -0.174; all 18 settings ≤ 0; `runs/exp157_t2_next_three/gate/f0/CLOSURE.md` |
| exp157(c) T2 per-unit first-spike + burst timing identifier | per-unit mean first-spike bin and ISI<4 ms burst fraction, whitened Gaussian identifier | **KILL (inner, fold 0)** | inner gain -0.254 / -1.034 / -2.845 at alpha 0.1 / 0.25 / 0.5; `runs/exp157_t2_next_three/timing/f0/CLOSURE.md` |
| exp160 T2 ON/OFF ink-channel split | DoG σ1−σ3 polarity; split [|D|,D]/√2 vs unsigned |D| control; ridge→neural LL | **KILL (inner, fold 0)** | α*=0; split −0.097/−0.128/−0.160 vs ctrl −0.068/−0.094/−0.146 at α 0.05/0.10/0.20; `runs/exp160_t2_onoff_ink/f0/CLOSURE.md` |
| exp161 T2 factor-variance LL | 8 PCA axes on within-glyph Anscombe residuals; glyph-specific var; fuse into shipped T2 | **KILL (inner, fold 0)** | α*=0; −0.42/−1.63/−4.33 at α 0.25/0.5/1.0; `runs/exp161_t2_factor_view/f0/CLOSURE.md` |
| exp162 T2 temporal-consistency SSL | masked InfoNCE on neural_features4 windows; cosine bank vs unmasked ctrl | **KILL (inner, fold 0)** | α*=0; mask −0.042/−0.117/−0.119 (ctrl −0.024/−0.003/−0.001); `runs/exp162_t2_temporal_ssl/f0/CLOSURE.md` |
| exp158 T2 stronger forward twin (fold 1) | ForwardV1Real+unit gain, 100 ep, deterministic syn day, 2-real-day matched IDs | **KILL (inner, fold 1)** | best k1 α0.05 +0.066 < +0.10 advance; k0 α0.05 +0.063; no outer; twin-synth line closed; `runs/exp158_t2_strong_twin/f1/CLOSURE.md` |
| exp159 T2 explicit IFR exp kernels (8 ms) | causal unit-area exp kernel → 10×25 ms windows; Anscombe; whitened Gauss ID; bin-smear control | **KILL (inner, fold 0)** | α* = 0; exact −0.030/−0.121/−0.390 at α 0.05/0.10/0.20 (ctrl −0.004/−0.073/−0.475); sub-bin timing adds no gain; `runs/exp159_t2_exp_ifr/f0/CLOSURE.md` |
| exp168 T2 self-training (TRANSDUCTIVE) | confident target-day pseudo-labels refit per-unit gain + KRR residual of view rates (cross-fitted), fused into shipped T2 | **PASS (both folds)** | per-fold selected: f0 +0.574 (z 2.96), f1 +0.436 (z 1.89); fixed no-negative setting st_rho0.4_kap4.0_r2_a0.25: f0 +0.406, f1 +0.254, all mice positive; ctrl ≈ 0; oracle ceiling ≈ +1.7–1.9 inner; `runs/exp168_t2_self_train/`, package `submissions/exp168_t2_selftrain/` |
| exp173 T3 repeat-block gain self-norm (TRANSDUCTIVE) | per-unit gain of each query repeat block vs training repeats | **KILL** | drift ≈ Poisson noise (ratio 0.987–1.015); Eq f0 +0.041 (z 1.50), f1 −0.002; `reports/exp173_177_t3_closures_2026-12-08.md` |
| exp174 T3 Retriever v2 (MPS, 5–6M params) | residual MLP, full softmax, glyph embedding; 4 and 8 windows; plus shipped-Retriever blend .30/.50 | **KILL** | V2w4 f0 −0.108, V2w8 −0.271 (overfits; R@100 40.8 → 29–33 %); blend raise f0 −0.09/−0.10, f1 −0.03/−0.08 |
| exp175 T3 template scaling | k same-session repeats × n gallery sessions (base only) | **DIAGNOSTIC** | k2→k3 +0.6…+1.0; n2→n3 +0.2…+0.4; 4th session +0.1…+0.3 |
| exp176 T3 cross-session ridge-mapped templates | cross-fitted ridge map of other sessions' templates, Gaussian LL into base | **KILL (inner, both folds)** | α* = 0 both folds; α>0 −0.3…−1.45 inner |
| exp177 T3 self-training (TRANSDUCTIVE) | confident query rows as pseudo extra repeat | **KILL (f0)** | inner plain; outer ρ .1/.2/.4 −0.50/−0.68/−0.73 (z ≤ −5.4); pseudo acc 6–21 % |
| exp178 T3 raw/KRR same-session template mix | b = R/(R+κ) raw mean into view templates + rates | **KILL (f0)** | inner κ*=∞; outer κ 12/6/3 −0.73/−1.36/−2.02 (z ≤ −7.3) |
| exp179 T3 cross-mouse Retriever pretrain | trunk pretrained on other mouse, exp70 retrain | **KILL (neutral)** | f0 +0.036 (z 0.57), f1 −0.046 (z −0.72) |
| exp149b T1 R20 parity | reproduce packaged `Arm_B_iso` R20 choices from v4 bag + rel_v4 | **PASS (2720/2720)** | `runs/exp149b_t1_r20_parity/REPORT.json`; exp99's earlier 151-row gap came from the refit bag |
| exp149c T1 utility shrinkage (per-block) | U' = (1-λ)U + λ·100·I, λ ∈ {0, .05, .10, .20} | **KILL (outer)** | inner f0 λ*=0.10 (gain +0.21, exp40 forest, user-approved deviation); outer f4 +0.255, f5 +0.221 vs +0.30 gate; `runs/exp149c_t1_shrink/CLOSURE.md` |
| exp166 T3 block-bijection decode | Hungarian on E=revised·Uᵀ / on log p; Sinkhorn τ∈{.05,.1,.2,.5}+MBR on exp70 `revised` (control == exp70 exactly) | **KILL (both folds)** | f0 Δ −1.74 (B) / −2.11 (C) / −1.14 (D τ0.5), f1 −1.56 / −2.23 / −1.14, all z ≤ −8.6; exact hits +0.3–1.1 pp but non-exact rows lose ~2 OCF: per-row MBR reuses 500–1,100 hub glyphs per 2,408-row block for partial credit, bijection forbids it; `runs/exp166_t3_hungarian/CLOSURE.md` |
| exp180 T3 beyond-bank crisp outputs | consensus of top-K posterior glyphs; support-pruned MBR glyph | **KILL (both folds)** | −4 to −9; bank glyphs are right; `reports/exp180_t3_beyond_bank_2026-12-09.md` |
| exp181 T3 soft Sinkhorn | τ∈{.75..3}, iters {1,3,30}, geometric mix | **KILL** | T3 decode/output side closed; `reports/exp181_t3_soft_sinkhorn_2026-12-09.md` |
| exp182 T2 LDA-template self-training (TRANSDUCTIVE) | EXP168 + pseudo-labelled LDA templates, st_rho0.6_kap1.0_a0.5 | **PASS** | f0 +0.32, f1 +0.41; package `submissions/exp182_t2_lda_selftrain` |
| exp183 T2 metric-net self-training | fine-tune EXP122 metric net on pseudo pairs | **KILL** | `reports/exp183_t2_metric_self_train_2026-12-09.md` |
| exp184 T2 EM round 2 | second self-training round on EXP182 | **≈ EXP182** | `reports/exp184_t2_em_round2_2026-12-09.md` |
| exp185–188 | T1 self-train; T3 fine bins / cross-mouse CCA latent / stroke LL | **KILL / not promotable** | best exp187 +0.06/+0.03; `reports/exp185_188_closures_2026-12-09.md` |
| exp189 T1 render variants | stroke width, blur, font, shift vs shipped render | **KILL (at ceiling 98.8)** | `reports/exp189_190_render_and_loss_diag_2026-12-09.md` |
| exp190 loss diagnostic | OCF by truth rank, exact-hit share | **DIAGNOSTIC** | T3 exact 4.2% rows → 18% score; T2 exact 20.9% → 56%; rank-1 70.8 vs rank 2–5 31.0 |
| exp191 T2 pseudo-label selection rules | margin / view agreement / mutual-best / calibrated weight | **KILL** | all + f0, − f1; cleaner labels don't move score; `reports/exp191_t2_pl_precision_2026-12-09.md` |
| exp192 T2 window-shift TTA (TRANSDUCTIVE) | average EXP182 log-posteriors over test-day window shifts −2..+2 bins | **PASS** | 5-shift f0 +0.64 (z 3.03), f1 +0.12; pooled +0.375; inner-selected pooled +0.378, z 2.74; package `submissions/exp192_t2_window_tta` (852 T2 images changed) |
| exp193 T2 blend EXP182/EXP184 | log-posterior blend w∈{.25,.5,.75}; PL union | **NEAR MISS** | w .5 pooled +0.16, z 1.49; top-1 agreement 81–86%; union −0.12 |
| exp194 blend50 + window TTA | stacking test | **≈ EXP192** | +0.39 (z 2.54) vs EXP192 +0.375 (z 2.52); EXP192 stays the candidate |
| exp195 window TTA on T1/T2/T3 | T3 shifts/width through exp69+70; T2 wider grid on EXP192; T1 shifts on JointTwinV4 | **KILL / post-hoc lead** | T3 all |Δ|<0.07; T1 outer −0.11; T2 grid15 +0.18 z 1.91 (post hoc) |
| exp196 T2 grid15 pre-registered confirm | f2 (session2) / f3 (session1) held out, no selection | **FAIL** | +0.009 / +0.083, pooled z 0.58; EXP192 vs EXP182 on f2/f3 +0.30 (independent support) |
| exp197 T2 learned top-K identity reranker | LightGBM over 26 view/shift/agreement features, top-50 | **KILL** | pooled −0.06 to −0.33; raises exact hits, loses MBR partial credit |
| exp199 T3 reranker v2 | EXP186–188 terms as ranker features | **KILL** | −0.40 / −0.56 (z ≤ −3.3) |
| exp200 T3 stroke gate (M spec) | learned gate promoting stroke-retriever glyphs outside exp70 top-100 (EXP188 and stroke-map MLP) | **FAIL** | gate ~never fires; ceiling 4–5 % rows |
| exp201 T2 OCF-target reranker | regress realised OCF, fuse with E | **FAIL** | pooled −0.15 (z −1.50) |
| exp198 T2 metric-net seed ensemble | 7 / 15 seeds through EXP192 | **FAIL** | s7 +0.13 (z 1.18), s15 −0.13 |
| exp202 carry-over / next window (host note) | needs presentation order | **NOT BUILDABLE** | per-trial-relative times only; rows shuffled vs presentation |
| exp203 RF-coverage weighted glyph kernel | per-mouse ridge-R² map, floor .25/.5 | **FAIL** | outer −0.16 / −0.02 |
| exp204 acuity-matched blurred kernel | σ 1/2/3 | **FAIL** | outer −0.19 / −0.31 / −0.37 |
| exp205 T2 metric nets retrained on new views | 300 nets, blur / RF / both | **FAIL** | −0.17 / 0.00 / −0.12; ~0.1 OCF per-cell float noise in self-train pipeline |
| exp251–255 presentation order + T3 NeuroCLIP/CrossMouse fusion | order recovery; NeuroCLIP+generator Task 3 | **KEEP (T3 LB)** | public LB 63.03739 → **63.18019**; Task 3 fusion kernel + reports under `reports/exp251_*` … `what_worked_exp251_255.md` |
| exp256–257 presentation order / T1 clean | order solved; T1 clean | **KEEP** | `reports/exp256_presentation_order_solved_2026-12-24.md`, `reports/exp257_task1_clean_2026-12-24.md`; FAB also logs EXP256+257 KEEP 91.54087 |
| exp258–259 mouse2 T3 / overnight | mouse2 Task 3; overnight | see reports | `reports/exp258_mouse2_task3_2026-12-24.md`, `reports/exp259_overnight_2026-12-24.md` |
| exp260 Task 4 novel glyphs | session6 open-set MBR OCF (batched + custom Best autograd) | **IN PROGRESS** | host Task 4 2026-12-25; `reports/exp260_task4_2026-12-25.md`; scripts `scripts/exp260_task4/` |
| exp167 T3 5-seed Retriever ensemble | mean of 5 seeds' `other` posteriors → unchanged exp70 rescore → per-row MBR | **KILL (both folds)** | f0 +0.050 (z 0.96), f1 −0.096 (z −1.68); seed-0 == exp70 asserted; `runs/exp167_t3_seed_ensemble/CLOSURE.md` |
| exp170 T2 day-shift tax (diagnostic, fold 0) | single-trial query; same-day vs cross-day templates; one fixed diag-Gauss identifier | **DIAGNOSTIC** | mice1 no tax at matched 3 trials (top-20 5.9 vs 5.9–7.1 %); mice2 large ranking tax (3.2 → 1.0–1.4 %), per-day centring recovers it (→ 6.7 %); exact-OCF gaps small at this weak operating point (pooled −0.04/−0.22 n.s.); `runs/exp170_t2_dayshift_tax/CLOSURE.md` |
| exp170b T2 day-shift tax, multi-rep queries (f0+f1) | 2-rep same vs cross; 4-rep (test format) cross raw vs per-day centred | **DIAGNOSTIC** | no same-day advantage at matched trials (+0.14 f0 / −0.28 f1); mice2 tax is session4-specific (f1 none); per-day centring +0.76 (z 3.6) f0 / +0.35 (z 2.2) f1 at Q4 — but T2_1+EXP122B already centre/scale every term per day, so EXP171 has nothing to add (not run); `runs/exp170b_t2_dayshift_tax_multirep/CLOSURE.md` |
| exp149d T1 λ0.10 rule-1 re-check | exp149c per-sample z, vs shipped per-mouse τ (0.16/0.12) and vs τ0.22 | **FAIL rule 1** | exp149c used τ 0.22, not the shipped τ; vs shipped: f0 −0.014, f4 +0.115 (z 1.48), f5 +0.076 (z 1.10); not submitted; `runs/exp149d_t1_shrink_z/CLOSURE.md` |
| exp172 EXP122B γ2 grid → 3.0 (4 folds) | G2 + {1.5, 2, 3}; inner-LODO re-lock; single outer read | **NULL / KILL** | inner lock unchanged on all 4 folds (Δ 0); γ2 interior optimum in [0.5, 1.0]; γ2 1.5/2/3 cost −0.17…−0.82 inner; `runs/exp172_t2_gamma2_grid/CLOSURE.md` |
| exp149 T1 utility shrinkage | `(1−λ)U + λ·100·I` on cached R20 logits | **NOT RUN (parity)** | cached R20 decode matches 2569/2720 `Arm_B_iso` rows; closed this cycle; `runs/exp149_t1_closure/CLOSURE.md` |
| solo pixel DDPM (S1) | conditional DDPM, 4.0M params, 120 epochs, mice1 fold 0 | **DEAD END** | pure DDPM medoid 9.32 (ValS1 n=340); DDPM forward rerank 9.47; hybrid 8+16 19.84 ≈ exp03 floor; `runs/solo_s1_ddpm/SYNERGY_DEAD_END.json`; ban pixel DDPM from exp08 |
| solo forward V1 identifier (S2/S3) | 1.24M-param forward V1 model used as glyph identifier, mice1 fold 0 | **KILL** | S2 MBR 22.71 vs exp10 champion 25.95 (exp07 29.95); S3 MBR 21.07 vs exp10 champion 20.42 but vs shipped exp70 T3 24.38 (S3 top-1 0.28%); `runs/solo_forward_v1/mice1_fold0_results.json` |
| AUDIT Sinkhorn paradox | why T2_1 Sinkhorn +16pp vs EXP112 +5pp | done | row_z≈noop; **col_z / rank_gauss** cut util; med_row_std drives scale |
| AUDIT STTwin5 | exp100 ST5 | **ST5_LEAK_CONFIRMED** | poisson diagonal gain |
| exp107 vision kernels | nonlinear K FEV | **STEP1_FEV_KILL** | multi-kernel FEV insufficient |

### Structural finding (2026-12-06) — selection ceiling

T2_1 Fold-0 **oracle@20 Exact ≈ 81.7 / 64.2 (mean ~73)** vs MBR **46.4 / 31.5 (mean ~39)**. GT is in the top-20 on 77.5% / 56.9% of rows, but every post-hoc shortlist model tried (confusion graph, visual ink, Gaussian Y9, cross-mouse C, oracle-imitating LR) **fails to beat MBR**. Closing the gap requires **better primary likelihoods** (view/time/match/Retriever), not another reranker on frozen P.

T3 post-hoc fusion of matcher / 10U-LDA / Y9-ECOC likewise dead. Next leap class: new primary evidence or a ≥300k-param net that beats `CHAMPION.json` by ≥+0.5 on Mac MPS (cloud gate).

### Coverage update (2026-12-07) — exp154–157

Fold-0 locked-protocol tests closed three previously unchecked directions plus two earlier primary-likelihood probes:

| Direction | Exp | Fold-0 verdict |
|---|---|---|
| NB count likelihood in T2 view | exp154 | KILL (mean −0.045) |
| Whitened shrinkage Gaussian identifier | exp155 | KILL (inner) |
| Tau × top-K restricted MBR decode | exp156 | NOT PROMOTED (f0 pass, f1 inner null) |
| Forward-twin synthetic pairs | exp157(a) | NOT PROMOTED (`KILL_OUTER`, z 2.21 < 2.5; outer day consumed) |
| Uncertainty-gated identifier | exp157(b) | KILL (inner) |
| Per-unit first-spike + burst timing | exp157(c) | KILL (inner) |

Coverage closed through overnight 2026-12-08: ON/OFF (exp160), IFR (exp159), twin-synth (exp157/158), temporal-consistency SSL (exp162), factor-variance view (exp161). Do not re-tune exp157(a) on its consumed outer day.

## Environment pin (found 2026-12-08)

The shipped T2 (EXP121/EXP122B refit) rebuilds exactly **only in the `siclink-bci` venv (scipy 1.13.1)**. In the `siclink` venv (scipy 1.17.1), `scipy.linalg.eigh` in `time_components` returns different eigenvector signs for ~40 % of (unit, component) GEVP filters (mice1 158/402, mice2 100/234). That flips x10 features 6–8, breaks `x10_generic` parity (max |Δ| 26.8) and changes 313/2748 mice1 T2 ids. Build any T2 package with `/Users/mz/.venvs/siclink-bci/bin/python`. New experiments that train their own models should use `siclink/gevp_sign.time_components_signed` (largest-|.| entry positive; verified identical across both scipy versions). T3 exp70 is unaffected (its use of the filters is sign-invariant; exp166 reproduced exp70 exactly in `siclink`).

## Hard bans (still active)

1. **`hybrid_S` / `hybrid_exact_ocf_2748.npz`** — Dead End #15; never load for gates or packaging.
2. **No cloud R&D** until Mac MPS solo clears `CHAMPION.json` by ≥+0.5 OCF (full fold, ≥300k params).
3. **No full 87,936 refit / 30,200 pack** until 2-fold CV beats champion (`Δ≥+0.30`, `z≥2.5`).
4. Do not edit `sources/**` OCF. Prefer `siclink/`, `scripts/run_exp*.py`, `runs/<exp>/`.

## Biggest remaining holes (vs #1)

| Task | Approx live / Fold-0 ref | Hole note |
|---|---|---|
| T3 | Exact ≈22.52 | Largest equal-mean hole; standalone neural metrics keep landing ~19–21 |
| T2 | Exact ≈39–40 fused | γ2 already ceiling on f1/f3; identifiers / NB view / timing / gated inject / weak twin all KILL or near-miss; need new primary evidence |
| T1 | strong relative to T2/T3 | Protect refine / CAND path; open-set experiments often regress |

## Script / package map (exp124–157)

| Path | Role |
|---|---|
| `scripts/run_exp124_tl_final.py` … `run_exp132_t3_biject.py` | Experiment runners |
| `scripts/run_audit_4789_reanchor.py` | LB 47.89 slot re-anchor audit |
| `scripts/run_exp154_t2_nb_view.py` | T2 NB view likelihood |
| `scripts/run_exp155_t2_whitened_gauss.py` | T2 whitened Gaussian identifier |
| `scripts/run_exp156_t2_decoder_select.py` | T2 tau × top-K restricted MBR |
| `scripts/run_exp157_t2_next_three.py` | T2 twin / timing / uncertainty-gate (modes) |
| `scripts/run_exp158_t2_strong_twin.py` | T2 stronger twin (fold 1; KILL inner) |
| `scripts/run_exp159_t2_exp_ifr.py` | T2 explicit IFR exp-kernel features |
| `scripts/run_exp160_t2_onoff_ink.py` | T2 ON/OFF ink-channel split |
| `scripts/run_exp166_t3_hungarian.py` | T3 block-bijection decode (KILL) |
| `scripts/run_exp170_t2_dayshift_tax.py` | T2 day-shift tax diagnostic |
| `scripts/run_exp170b_t2_dayshift_tax_multirep.py` | T2 day-shift tax, multi-rep queries |
| `scripts/run_exp149d_t1_shrink_z.py` | exp149c per-sample z vs shipped T1 τ |
| `scripts/run_exp172_t2_gamma2_grid.py` | EXP122B γ2 grid extension (bci venv) |
| `scripts/run_exp167_t3_seed_ensemble.py` | T3 5-seed Retriever ensemble |
| `scripts/run_exp173_t3_repeat_selfnorm.py` … `run_exp179_t3_crossmouse_pretrain.py` | T3 overnight round (all KILL / diagnostic) |
| `scripts/exp251_presentation_order/` … `scripts/exp260_task4/` | o3q3w6 EXP251–260 + Task 4 (see `reports/exp251_*` … `exp260_task4_2026-12-25.md`) |
| `kaggle_kernels/siclink-task3-fusion/` | Task 3 fusion kernel from o3q3w6 |
| `scripts/mac_guard.sh` | one-job Mac runner with memory watchdog |
| `scripts/run_exp156_package.py` | exp156 T2-decode one-change package (build in `siclink-bci` venv) |
| `siclink/gevp_sign.py` | sign-canonical GEVP filters for new scripts |
| `siclink/exp126_convnext_v1/` | ConvNeXt e2e |
| `siclink/exp127_t3_cross_neural/` | LOGO / Gaussian LL |
| `siclink/exp129_spike2vis/` | Spike2Vis |
| `siclink/exp130_align/` | Cross-unit LOO align |
| `siclink/exp131_hgrm/` | HGRM + 13-ch features |
| `siclink/exp132_t3_biject/` | Bijection Sinkhorn metric |

Reports live under `runs/<exp>/REPORT*.json` / `CLOSURE.md` (often gitignored / local-only). Dated state: `reports/research_state_2026-12-07.md`.
