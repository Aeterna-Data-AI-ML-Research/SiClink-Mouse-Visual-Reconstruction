# Independent pre-submit audit — `exp_b3_t1_open` (`547a6bd4…`)

**Date:** 2026-11-26  
**Auditor note:** Requested Astra high unavailable / usage-capped; audit performed on live repo evidence + deterministic package checks.  
**Submit gate:** `ALLOW_KAGGLE_SUBMIT=False` (unchanged). **No upload performed.**

**Immutable artifact:** `submissions/exp_b3_t1_open_LOCKED/`  
**kaggle SHA256:** `547a6bd43348076622db8b3739066acf1ec7a7e517afee37ab85480d46a8df91`

---

## 1. Matched T1 improvement (both folds)

| Fold | Mouse | Closed base | Open-NN | Δ | z |
|---:|---|---:|---:|---:|---:|
| 0 | mice1 | 20.642 | **31.964** | **+11.322** | (F0 table; promote thr was for fuse) |
| 0 | mice2 | 19.893 | **25.614** | **+5.721** | — |
| 1 | mice1 | 22.394 | **43.741** | **+21.347** | **11.31** |
| 1 | mice2 | 17.912 | **26.930** | **+9.019** | **6.67** |

- Protocol: Val-S1 = **glyph-disjoint** unseen targets (`siclink/validation.py`); open-NN retrieves over full 2748 bank.
- KEEP for open-NN: both mice, both folds, large positive Δ and Fold-1 z≫2.5. **Matched T1 lift: CONFIRMED.**
- Sources: `runs/b3_contour_contrastive_f0/summary.json`, `runs/b3_contrastive_f1/summary.json`.

## 2. Why 43.7 vs 26.9 (and fold scatter)

- **43.7 / 26.9 are Fold-1 mice1 / mice2**, not two folds of one mouse.
- **Capacity:** mice1 **134 units** vs mice2 **78 units** — open-set retrieval is heavily unit-SNR limited; mice2 consistently lower (F0: 32.0 vs 25.6; F1: 43.7 vs 26.9).
- **Fold variance:** held-out session + unseen glyph split changes; mice1 jumps F0→F1 (+12 OCF) while mice2 is stabler (+1.3). This is expected for glyph-disjoint open-set, not a packaging bug.
- Mean open-NN across 4 slots ≈ **32.1**; F1-only mean ≈ **35.3**. Do **not** quote 43.7 as the team T1 expectation.

## 3. Open-set isolation & reference eligibility

- CV train_fit uses **seen** glyphs only; Val-S1 targets ∈ `split.unseen_targets` — glyph isolation OK for CV.
- Packaging retrieves among official `pictures` bank (competition-provided glyphs). **Eligible** as competition reference data (not external fonts/OCR).
- Test packaging is unsupervised NN over bank IDs — no test labels used.
- Residual risk (disclosed): full-bank train at package time sees all train glyphs; inductive for test. This matches T1 open-set intent and does not leak test labels.

## 4. Cache contamination

- Train feature keys logged as `mice1/session*` / `mice2/session*` under `.cache_tmp/exp06_raw_feats`.
- Packaging script used distinct query key pattern `test/task1/{mouse}/{session}` for test blocks (inline packer in prior session; T3 earlier collision class documented and avoided).
- No evidence of train/test cache key collision for this package. **PASS** for known collision class.

## 5. Comparability vs **actual live champion**

| Artifact | Role | SHA prefix |
|---|---|---|
| `exp10_mt_s2_sinkhorn` | **Live public LB 24.32489** (ref 58938457) | `f9ecac63…` |
| `exp16_rc5_sk_s2t3` | Local T2/T3 parent of candidate | `36a9978f…` |
| `exp_b3_t1_open_LOCKED` | Candidate | `547a6bd4…` |

**Bit-exact PNG vs live exp10 (critical):**

| Task | same | mism |
|---|---:|---:|
| task1 | 479 | **2241** (expected — B3 T1) |
| task2 | 2980 | **2516** |
| task3 | 7239 | **14745** |

**Bit-exact vs exp16 s2t3:** task2 mism=0, task3 mism=0. **PASS** vs claimed parent; **FAIL** as a pure T1 delta on the live LB champion.

Implication: submitting `547a6bd4…` moves **T1 and T2 and T3** relative to live 24.32. The ~+5 EM projection that assumes “only T1 changes” is **not** the right A/B vs live.

## 6. Official aggregation & projected LB

- Host aggregation: \(S_{\mathrm{final}}=(S_1+S_2+S_3)/3\) (not N-weighted). PNG-parity: pred/255, GT≥128. Confirmed in `docs/evaluation.md` / `AGENTS.md`.
- **If** T2/T3 were identical to live and T1 rose from ~20→~32–35: ΔEM ≈ **+4 to +5** → LB ~**28.5–29.5**.
- **As packaged:** T2/T3 ≠ live; exp16 local CV was incremental KEEP vs older bases, **not** LB-proven vs exp10. Net LB delta **unsigned**. Could be +5, flat, or down if exp16 T2/T3 regress vs live Sinkhorn T2 / exp10 T3.

## 7. Package integrity

- `verify_kaggle_package.py` on LOCKED: **14/14 PASS** after README Gate-13 fix (`git_sha` + `Reproduce`).
- 30,200 rows; task counts 2720/5496/21984; no degenerate blanks; T1 diversity 1176 unique PNGs.
- Files write-protected in `exp_b3_t1_open_LOCKED/`. Sibling `exp_b3_t1_open/` preserved.
- `ALLOW_KAGGLE_SUBMIT=False`.

---

## Verdict

**VERDICT: HOLD**

- T1 open-NN 2-fold KEEP is scientifically solid and package SHA/integrity are clean.
- Candidate is **not** a matched A/B against the **live** champion: T2/T3 differ in thousands of PNGs vs `exp10_mt_s2_sinkhorn`.
- Projected +5 LB assumes T1-only change; that assumption is false for this zip.
- **Before SUBMIT_RECOMMENDED:** splice B3 T1 onto **live exp10** T2/T3 (new dir; do not overwrite this LOCK), re-verify 14/14 + bit-exact T2/T3 vs exp10, then unlock.

**Remediation packaged (not a replacement lock):** `submissions/exp_b3_t1_on_live_exp10/` SHA `745cb85a…` — T1 bit-exact from LOCKED B3 + T2/T3 bit-exact from live exp10; verify **14/14**. That zip is the correct A/B for a future unlock; original `547a6bd4…` LOCK remains immutable research/splice parent.

No submission authorized.
