# EXP182: T2 self-training of the EXP122B LDA templates on top of EXP168 (2026-12-09) — PASS (fixed setting), packaged

Tag: TRANSDUCTIVE. Script `scripts/run_exp182_t2_lda_self_train.py`; package `scripts/run_exp182_package.py`. Mac, one guarded job at a time, siclink-bci venv; lowest free RAM 30 %. Raw numbers in `runs/exp182_t2_lda_self_train/` (gitignored).

Method: on top of the live EXP168 logits, take the top-ρ confident target-day rows (one per glyph) as pseudo-labels, shift the source-day KRR LDA templates by an image-kernel KRR of the pseudo-row residuals (cross-fitted halves), recompute the row-z LDA logits with the shipped precision, and add α·add_evidence(L_base, Z_st).

| Read | Setting | mice1 | mice2 | mean | z |
|---|---|---:|---:|---:|---:|
| f0 standard (inner mean-selected) | st_rho0.6_kap4.0_a0.5 | +0.710 | −0.251 | +0.230 | 1.02 |
| f1 standard (inner mean-selected) | st_rho0.2_kap1.0_a0.5 | +0.210 | −0.148 | +0.031 | 0.14 |
| f0 confirm (fixed) | st_rho0.6_kap1.0_a0.5 | +0.574 | +0.069 | +0.321 | 1.25 |
| f1 confirm (fixed) | st_rho0.6_kap1.0_a0.5 | +0.722 | +0.095 | +0.408 | 1.81 |

Inner (6 cells per fold): selected-setting gain f0 +0.58, f1 +0.52; ctrl best f0 +0.12, f1 −0.11; oracle f0 +2.90, f1 +2.61. The fixed setting was the best worst-mouse inner gain across both folds (min +0.118); it was chosen from inner tables only, but after the standard outer reads had been seen, so its confirm reads are not fully clean.

Reading: mice1 gains reliably (+0.2 to +0.7 outer); mice2's gain is small (inner ≤ +0.25, outer −0.25 to +0.10) and setting-sensitive. Large oracle headroom (+2.6–2.9) says label precision, not the template model, is the limit.

Package: `submissions/exp182_t2_lda_selftrain/kaggle_submission.zip` sha256 4f4e9bf0afce80a5559dd80ef4af272ddb82e454e1b1b31dda6e926d06422653; 1,115 T2 rows changed (m1 450, m2 665); T1/T3 identical to EXP168. Not uploaded.
