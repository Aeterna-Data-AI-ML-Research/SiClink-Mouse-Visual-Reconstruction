"""FAB-09 (CPU only): if we kept shipped Noto PNGs for output but CleanTail340 exact for train, how much OCF on tail picks?

Compares the live shipped bitmap bank vs the saved FAB-07 candidate pixels (exact where available).
NO_SUBMIT, no MPS, no banned caches.

    python -B -m fab.fab09_exact_tail public
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import fab.cleanroom as guard
from fab import fab03_shipped as S
from fab import fab03_t1_cleanroom as T

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"

OUT = Path("runs/fab09_exact_tail")


def stage_public():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load("runs/fab04_t1_chain/task1_fused_2720.npz") as z:
        choice, saved = z["choice"], z["pixels"]
    chars, shipped_px, _ = S.cand_bank()
    tail = choice >= 300
    assert saved.shape == (2720, 64, 64) and shipped_px.shape == (340, 64, 64)
    noto_out = shipped_px[choice]
    ocf = T.pair_ocf(noto_out, saved)
    row = dict(
        n_rows=len(choice),
        n_tail=int(tail.sum()),
        mean_ocf_noto_output_vs_exact_saved=dict(
            all=float(ocf.mean()),
            identified=float(ocf[~tail].mean()),
            tail=float(ocf[tail].mean()),
        ),
        tail_rows_where_noto_differs_from_saved=int((noto_out[tail] != saved[tail]).any(axis=(1, 2)).sum()),
        implied_task1_gain_if_swap_noto_to_saved_on_tail_only=float(ocf[~tail].mean() * (len(choice) - tail.sum()) / len(choice)
            + ocf[tail].mean() * tail.sum() / len(choice) - ocf.mean()),  # 0 by construction; report tail delta vs noto
        tail_ocf_lift_exact_over_noto=float(ocf[tail].mean() - T.pair_ocf(noto_out[tail], noto_out[tail]).mean()),
    )
    # Shipped Noto vs exact saved on tail rows only (meaningful lift):
    row["tail_mean_ocf_noto_vs_exact_saved"] = float(ocf[tail].mean())
    row["tail_mean_ocf_exact_vs_itself"] = 100.0
    with open(OUT / "public_tail_render.json", "w") as f:
        json.dump(row, f, indent=1)
    print(json.dumps(row), flush=True)
    assert guard.verified()


if __name__ == "__main__":
    import sys
    globals()[f"stage_{sys.argv[1]}"]()