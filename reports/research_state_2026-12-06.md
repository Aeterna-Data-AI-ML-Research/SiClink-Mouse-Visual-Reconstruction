# SiClink research state, 2026-12-06

Scope: local Mac MPS/CPU only. `ALLOW_KAGGLE_SUBMIT = False`. No cloud, no packaging, no edits under `sources/`. Live LB 47.89 (shipped `runs/autoresearch/CHAMPION.json`, package `submissions/exp121_candidate`). Leader 59.62. Deadline 2027-01-20.

## Bottom line

No locked-gate pass this session. Every candidate tested was killed or closed. The shipped T1/T2/T3 stack stands. The remaining gap to the leader (about 12 points) is not reachable by the tested families.

## Results by task

### T1 (Arm_B_iso, exp85/exp100/exp121)
- **Parity (EXP149b): PASS.** The packaged reference `public_R20_choices.npz::Arm_B_iso` reproduces 2720/2720 from the v4 bag (`exp84_v4`) and `rel_v4_power05`. The earlier 151-row gap came from the exp99 NumPy path, which used the refit2748 bag and `rel_2748`. Report: `runs/exp149b_t1_r20_parity/REPORT.json`.
- **Utility shrinkage (EXP149c): KILL at outer.** U' = (1-λ)U + λ·100·I, per-block decode. Preflight matched stage 1 exactly on folds 4 and 5. Inner (fold 0, `exp40` forest, user-approved deviation): λ\* = 0.10, gain +0.21. Outer (`exp44` forests): fold 4 +0.255, fold 5 +0.221, both below the +0.30 gate. Sign consistent, magnitude short. Closure: `runs/exp149c_t1_shrink/CLOSURE.md`.
- A first pooled attempt (4 sessions per mouse) was discarded because it is not the shipped setting.

### T2 (view/time/match primary, shipped LDA fusion)
- **Selection ceiling:** fold-0 oracle@20 about 73 vs MBR about 39. Post-hoc rerankers do not close this (from earlier sessions).
- **Term ablation (EXP147):** every term in `L_base` carries signal. Removals hurt.
- **Per-mouse LDA (EXP148):** fold 0 +1.03 PASS, fold 1 −1.02 KILL. Closed.
- **Identification families (EXP151, EXP152):** ridge (EXP151), contrastive dual tower (A), RBF KRR (B), cosine kNN (D), CCA (E). All killed at the inner stage (α\* = 0). Stacking (C) not run, since no identifier had a positive inner signal. Closures in `runs/exp151_t2_ridge_identifier/f0/CLOSURE.md` and `runs/exp152_t2_identifiers/f0/CLOSURE.md`.
- Survey and ranked shortlist: `reports/identification_survey_2026-12-06.md`.

### T3 (retriever + reranker, shipped exp69/exp70, fold-0 mean 22.52; mice1 24.38)
- **Retriever-loss family (EXP144 to EXP146, EXP153):**
  - EXP144 hard-negative blend: fold 0 +0.311 CONTINUE, fold 1 +0.280 KILL. Seed re-runs both KILL.
  - EXP145 OOF cross-fit, top-40 pool: fold means 22.46 / 22.54, below the shipped reranker by 0.06 / 0.09.
  - EXP146 reranker swaps: best fold-0 arm +0.045. Closed.
  - EXP153 listwise over per-query top-200 shortlist: mice1 fold 0 23.845 vs 24.38 (delta −0.535, gate +0.50). KILL. Closure: `runs/exp153_t3_shortlist_listwise/CLOSURE.md`.
- **Standalone neural T3 (earlier):** exp126 ConvNeXt killed at stage 1 FEV; exp127 KILL; exp129 Spike2Vis (451k params) 18.7 mean; exp131 HGRM representation wall; exp132 bijection-aware 19.2. None reach 22.5.
- **Diagnosis:** on fold 0, about 1,100 trials per fold have the true glyph in the neural top-200 but outside the combined top-100. The blend promotes about 7 of them and the reranker about 28. Ranking inside the shortlist is the weak point, but retriever-loss variants have not moved it.

## Overall state

| Family | Status |
|---|---|
| T1 shrinkage | KILL (outer near-miss, consistent sign) |
| T1 parity | resolved |
| T2 identifiers (A/B/D/E) | KILL inner; C not run |
| T2 per-mouse LDA | KILL (fold 1) |
| T2 term ablation | no removable term |
| T3 hard negatives / OOF / pool width | KILL (fold 1 or below shipped) |
| T3 listwise top-200 | KILL (mice1 f0 −0.54) |
| T3 neural standalone | all KILL (≤ 19.2) |

## Caveats
- The T1 inner stage used one fold and the `exp40` forest (folds 1 to 3 lack decode caches and L84 twins). Disclosed in the closure.
- EXP153 was run after the approved angle overlapped EXP145; you chose to run it anyway. The result is in the record.
- Repo branch: `main` (verified after a branch-change notice).

## Next levers (not started)
1. A new primary-evidence source for T2 (the selection ceiling says primary likelihoods, not rerankers).
2. A T3 ranking signal that is not a retriever loss.
3. Pause and wait for new compute or a different approach.

---

**Superseded for live status by** `reports/research_state_2026-12-07.md` (exp154–157 closed; remaining gaps: IFR kernels, ON/OFF split, temporal-consistency SSL).
