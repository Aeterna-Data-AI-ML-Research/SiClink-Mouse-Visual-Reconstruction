# Research status — live LB 47.89 ladder

**As of 2026-12-05.** Equal-mean OCF; `ALLOW_KAGGLE_SUBMIT=False` until unlock.  
Compliance: tag inductive vs **transductive** arms separately (`docs/compliance.md`).

## Live anchor

| Slot | Value |
|---|---|
| Public LB (live) | **47.89296** (#23) |
| #1 Public LB | **59.61625** |
| Gap | **−11.723** LB ≈ **−35.17** combined OCF |
| Submit gate | `ALLOW_KAGGLE_SUBMIT=False` |

Shipped package lineage: **EXP121** (`exp100_safe` T1 + T2_1+EXP122B T2 + exp70 T3). Do not mix dead-end arms into the live zip without a dual-fold gate.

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
| AUDIT Sinkhorn paradox | why T2_1 Sinkhorn +16pp vs EXP112 +5pp | done | row_z≈noop; **col_z / rank_gauss** cut util; med_row_std drives scale |
| AUDIT STTwin5 | exp100 ST5 | **ST5_LEAK_CONFIRMED** | poisson diagonal gain |
| exp107 vision kernels | nonlinear K FEV | **STEP1_FEV_KILL** | multi-kernel FEV insufficient |

## Hard bans (still active)

1. **`hybrid_S` / `hybrid_exact_ocf_2748.npz`** — Dead End #15; never load for gates or packaging.
2. **No cloud R&D** until Mac MPS solo clears `CHAMPION.json` by ≥+0.5 OCF (full fold, ≥300k params).
3. **No full 87,936 refit / 30,200 pack** until 2-fold CV beats champion (`Δ≥+0.30`, `z≥2.5`).
4. Do not edit `sources/**` OCF. Prefer `siclink/`, `scripts/run_exp*.py`, `runs/<exp>/`.

## Biggest remaining holes (vs #1)

| Task | Approx live / Fold-0 ref | Hole note |
|---|---|---|
| T3 | Exact ≈22.52 | Largest equal-mean hole; standalone neural metrics keep landing ~19–21 |
| T2 | Exact ≈39–40 fused | γ2 already ceiling on f1/f3; need new evidence beyond LDA residual |
| T1 | strong relative to T2/T3 | Protect refine / CAND path; open-set experiments often regress |

## Script / package map (exp124–132)

| Path | Role |
|---|---|
| `scripts/run_exp124_tl_final.py` … `run_exp132_t3_biject.py` | Experiment runners |
| `scripts/run_audit_4789_reanchor.py` | LB 47.89 slot re-anchor audit |
| `siclink/exp126_convnext_v1/` | ConvNeXt e2e |
| `siclink/exp127_t3_cross_neural/` | LOGO / Gaussian LL |
| `siclink/exp129_spike2vis/` | Spike2Vis |
| `siclink/exp130_align/` | Cross-unit LOO align |
| `siclink/exp131_hgrm/` | HGRM + 13-ch features |
| `siclink/exp132_t3_biject/` | Bijection Sinkhorn metric |

Reports live under `runs/<exp>/REPORT*.json` (often gitignored / local-only).
