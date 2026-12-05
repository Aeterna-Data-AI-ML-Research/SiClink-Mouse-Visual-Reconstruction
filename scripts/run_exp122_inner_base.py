#!/usr/bin/env python3
"""EXP122 helper (CPU): inner 3-day LODO L_base for nested γ/τ tuning. For each inner val day v ∈ {s1,s2,s3}:
T2_1-style locked logits (β*, γ_krr=.96, dead_p0.25) trained on the OTHER TWO source days only. s4 is never read."""
from __future__ import annotations

import json
import os
import sys

os.environ["COPYFILE_DISABLE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, "/Volumes/pics/kaggle/SiClink/Untitled")
os.chdir("/Volumes/pics/kaggle/SiClink/Untitled")

import numpy as np

from siclink.exp121_core.common import MASTER, MICE, RUNS, fold_ctx, kernel_t2, load_train, log
from scripts.exp50_temporal_filters import time_bank
from siclink.exp95_s1.hooks import S1Hooks, build_locked_logits_s1, split_half_reliability, unit_w_dead

fold = int(sys.argv[1]) if len(sys.argv) > 1 else 0
ctx = fold_ctx(fold)
ids = ctx["ids"]
kernel = kernel_t2(fold)
beta_star = json.loads((RUNS / "exp95_s1_core/REPORT_exp95_s1.json").read_text())["beta_star"]
for mouse in MICE:
    raws = [load_train(mouse, s)[0][ids].astype(np.float32) for s in ctx["train_sessions"]]
    for v in range(3):
        out = MASTER / f"t2_inner_f{fold}_{mouse}_v{v}.npy"
        if out.exists():
            continue
        src = [i for i in range(3) if i != v]
        assert v not in src and ctx["heldout_session"] not in [ctx["train_sessions"][i] for i in [*src, v]]
        trial = raws[v]
        uw = unit_w_dead(split_half_reliability(trial), 0.25)
        wr = lambda x: x * uw[None, None, :, None]
        train_w = [wr(raws[i][:, :3]) for i in src]
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train_w]
        fit, days = map(list, zip(*(time_bank(x, p) for x, p in zip(train_w, profiles))))
        q, y = time_bank(wr(trial), np.mean(profiles, 0))
        L = build_locked_logits_s1(fit, days, q, y, kernel, S1Hooks(beta_target_within=float(beta_star[mouse]), gamma_krr=0.96))
        np.save(out, L.astype(np.float32))
        rank = (L > np.diag(L)[:, None]).sum(1)
        log(f"inner base f{fold} {mouse} val_day={ctx['train_sessions'][v]} top1={np.mean(rank == 0):.3f} r100={np.mean(rank < 100):.3f}")
log("inner bases done")
