# exp09 recovery plan (post exp08 LB drop)

## What went wrong yesterday

| Submit | publicScore | Track |
|---|---:|---|
| exp05_inductive | **22.63617** | inductive exp03 |
| exp08_transductive | **20.86957** | fuse + Sinkhorn |

Root cause: wrong recipe (TD fuse / thin ink / optimistic CV), not format failure.

## What we did now

1. **Staged `submissions/exp09_inductive`** = bit-copy of unsubmitted `champion_latest`
   - SHA `a2cec998…` · ink 0.195 · 14/14 PASS
   - S1/S2 = H1 Exact-OCF MBR · S3 = exp03 floor
   - Est. LB ≈ **22.89** (local 2-fold EM 20.76 vs floor 20.50)
2. **Enabled full-fold CV** in `closed_set_cv` (`full_fold=True` / `FULL_FOLD=1`, asserts Val-S3=7224)
3. **Unblocked H2** (leak fixed: train-only session prototypes)
4. **H2 S3 full-fold (leak-fixed)** — fold0 mean **17.70** (mice1 18.50 / mice2 16.90) vs floor 17.92 → **NO_PROMOTE** (stopped). Prior n≤400 scores were misleading.

## Next submit (when unlocked)

Upload **`submissions/exp09_inductive/kaggle_submission.zip`** — not exp08.
`ALLOW_KAGGLE_SUBMIT` stays False until explicit unlock.
