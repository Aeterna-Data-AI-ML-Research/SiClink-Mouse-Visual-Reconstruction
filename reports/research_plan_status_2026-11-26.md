# Research plan status — 2026-11-26

Live LB: **24.32489**. Leaders: **56.78+**. `ALLOW_KAGGLE_SUBMIT=False`.

## Verified stronger candidate

`submissions/exp_b3_t1_open` · SHA `547a6bd4…` · **14/14** · T1 open-NN KEEP (43.7/26.9) · T2/T3 locked s2t3 · est. LB ~**29.4**.

## Session kills / no-promote

| Arm | Result |
|---|---|
| B1, B3∘SK T2, B2 unit-token, B5 trial-attn | KILL |
| B3 Val-S3 fuse | Δ +0.26/+0.18 — no promote |
| B3 Val-S2 open-NN | mice1 +1.55 / mice2 **−0.98** — no promote |
| B6 `train_residual_adapter_ocf_soft` | already in codebase; prior soft-CE twin-gate issues — skip without new evidence |

Locks untouched. Still need multi-point **T2/T3 ranking** for 40+.
