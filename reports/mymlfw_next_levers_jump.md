# Next levers for an OCF jump (mymlfw 0.4 + SiClink best practice)

**Date:** 2026-11-24  
**Campaign:** `runs/mymlfw_siclink/siclink/`  
**Recipe:** `closed-set-bank-decode` · modality `neural`  
**Public LB floor:** 22.63617 (exp05)  
**Packaged local:** `exp09_s3_hybrid` · 2-fold EM **21.075** · est LB **~23.21** (not yet the public max)

## Verdict

Largest clean jump is still **closed-set Exact-metric decode on weak slots**, not TD fuse or generative-first. Use mymlfw for ledger / `png_parity` blend / equal-mean promote / PNG-zip check; keep training in `siclink/`.

## Score ladder (equal-mean OCF)

| Anchor | Value | Role |
|---|---:|---|
| Random crisp glyph (cal) | ~11.3 | Noise floor |
| Champion CV floors (pre-hybrid package) | 20.503 | Old EM floor |
| exp05 public LB | **22.636** | Submitted best |
| exp08 TD public LB | 20.870 | Killed (`td_uniqueness_trap`) |
| exp09_s3_hybrid 2-fold EM | **21.075** | Local packaged |
| exp09_s3_hybrid est LB | **~23.21** | If CV→LB gap holds |

## Open levers (ordered)

| ID | Lever | Why (best practice) | Expected Δ EM (band) | Gate |
|---|---|---|---:|---|
| **L1** | **S3/mice2** hybrid/Exact-OCF MBR full-fold splice | Only open slot still on exp05 floor; mice1 already +1.89 | **+0.15–0.45** if mice2 ≥~18.5–19.5 | Val-S3=7224; Exact matrix; splice-only |
| **L2** | **png_parity OOF blend** of diverse Exact towers | Orthogonal errors → stack after single recipe plateaus | **+0.20–0.80** | `blend --metric png_parity`; diversity not redundant |
| **L3** | S2 per-mouse τ / CSLS retune | S2 fold gap large (27.5 vs 20.9); calibrate, don’t rebuild | **+0.10–0.40** | One variable; full S2 n |
| **L5** | S2/mice2 session5 normalize | Task2 = session5 biology; mice2 weaker | **+0.15–0.50** on S2 | Per-(task,mouse) only |
| **L4** | Post-MBR ink / host@128 calibrate | Alignment to GT binarize; small polish | **+0.05–0.25** | After L1/L2; never blurry soft |

## Killed (do not reopen)

| Tag | Evidence |
|---|---|
| `td_uniqueness_trap` | exp08 LB 20.87 vs 22.64 |
| `soft_proxy_vs_exact_metric` | Exact-OCF / hybrid banks beat soft-IoU |
| `fold_subsample_invalid` | H2 n≤400 lied; full Val-S3 required |

## Promote rules (AGENTS + mymlfw)

- 2-fold CV vs champion: **Δ ≥ +0.30**, **z ≥ 2.5**, full fold sizes  
- Report **S1/S2/S3** then equal-mean (not N-weighted)  
- `submit check --kind kaggle_png_csv_zip` before any upload  
- No cloud until local MPS Fold-0 clears anti-waste gate  
- `ALLOW_KAGGLE_SUBMIT=False` until unlock  

## Immediate execution order

1. Run **L1** CV (S3/mice2 Exact/hybrid MBR, full 7224).  
2. If splice PASS → update `multitask.json` + package candidate.  
3. Export pixel OOFs → **L2** `blend optimize --metric png_parity`.  
4. `multitask promote-check` → PNG-zip check → hold for unlock.

Ledger: `runs/mymlfw_siclink/siclink/ledger/experiments.csv`  
Multitask: `runs/mymlfw_siclink/siclink/ledger/multitask.json`
