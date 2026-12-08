#!/usr/bin/env python3
"""EXP172 — EXP122B gamma2 (LDA weight) grid extension, zero new training.

Runs the unmodified scripts/run_exp122b_lda_fusion.py main() for one fold with ONLY the gamma2 grid extended:
    G2: (0, .1, .2, .35, .5, .75, 1.0)  ->  (0, .1, .2, .35, .5, .75, 1.0, 1.5, 2.0, 3.0)
(gamma1 and tau grids unchanged; 0..1.0 kept so the shipped lock stays reachable and the gamma2=0 parity assert holds.)
Selection is inner-LODO only (as EXP122B); the held-out day is read once. Outputs are redirected to
runs/exp172_t2_gamma2_grid/ and .cache_tmp/exp172_t2_gamma2_grid/ (the EXP122B report/caches are never written).
Afterwards the new locked arm is compared per sample to the SHIPPED EXP122B arm (its cached predictions).

Must run in the siclink-bci venv (scipy 1.13; see siclink/gevp_sign.py).
Usage: FOLD=k /Users/mz/.venvs/siclink-bci/bin/python scripts/run_exp172_t2_gamma2_grid.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np

import scripts.run_exp122b_lda_fusion as b
from siclink.exp121_core.common import MASTER, MICE, exact_png, fold_ctx, make_memo, zg

FOLD = b.FOLD
OUT = ROOT / "runs/exp172_t2_gamma2_grid"
CACHE = ROOT / f".cache_tmp/exp172_t2_gamma2_grid/f{FOLD}"
SHIPPED = ROOT / f".cache_tmp/exp122b_lda_fusion/f{FOLD}"
G2_EXT = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    src = ROOT / "runs/exp122_t2_crossday"
    shutil.copy(src / f"REPORT_f{FOLD}.json", OUT / f"REPORT_f{FOLD}.json")   # read-only input of main()
    shipped_rep = json.loads((src / f"REPORT_B_f{FOLD}.json").read_text())
    b.G2, b.OUT, b.CACHE = G2_EXT, OUT, CACHE
    b.main()                                                                   # writes OUT/REPORT_B_f{FOLD}.json
    new_rep = json.loads((OUT / f"REPORT_B_f{FOLD}.json").read_text())
    ctx = fold_ctx(FOLD)
    ids, pix = ctx["ids"], ctx["pix"]
    memo = make_memo(f"t2_f{FOLD}_run2b", [MASTER / f"memo_t2_f{FOLD}_run2.npz"])
    sc_new, sc_old, changed = {}, {}, {}
    for m in MICE:
        new = np.load(CACHE / f"pred_T2_1_boosted_lda_{m}.npy")
        old = np.load(SHIPPED / f"pred_T2_1_boosted_lda_{m}.npy")
        sc_new[m], sc_old[m] = exact_png(ids[new], ids, pix, memo), exact_png(ids[old], ids, pix, memo)
        changed[m] = int((new != old).sum())
    old_mean = np.mean([sc_old[m].mean() for m in MICE])
    assert abs(old_mean - shipped_rep["exact"]["T2_1_boosted_lda"]["mean"]) < 1e-6, "shipped EXP122B arm not reproduced"
    il_new, il_old = new_rep["inner_lock"], shipped_rep["inner_lock"]
    cat = lambda d: np.concatenate([d[m] for m in MICE])
    out = dict(
        fold=FOLD, heldout=ctx["heldout_session"], g2_grid=G2_EXT,
        shipped_lock=dict(gamma=il_old["gamma_star"], gamma2=il_old["gamma2_star"], tau=il_old["tau_star"],
                          inner_fast=il_old["inner_fast_boosted"]),
        new_lock=dict(gamma=il_new["gamma_star"], gamma2=il_new["gamma2_star"], tau=il_new["tau_star"],
                      inner_fast=il_new["inner_fast_boosted"], gamma2_on_boundary=il_new["boundary_saturation"]["gamma2"]),
        inner_fast_gain=il_new["inner_fast_boosted"] - il_old["inner_fast_boosted"],
        outer=dict(shipped={m: float(sc_old[m].mean()) for m in MICE}, new={m: float(sc_new[m].mean()) for m in MICE},
                   delta={m: float(sc_new[m].mean() - sc_old[m].mean()) for m in MICE}, changed_rows=changed,
                   pooled=zg(cat(sc_new), cat(sc_old))),
    )
    (OUT / f"EXP172_f{FOLD}.json").write_text(json.dumps(out, indent=1))
    print("EXP172", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
