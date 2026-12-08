#!/usr/bin/env python3
"""EXP149d — paired per-sample evidence for exp149c (T1 lambda 0.10) under submit rule 1.

Re-scores exp149c's outer folds 4/5 (exp44 forests) and inner fold 0 (exp40 forest) at lambda 0 vs 0.10 with the
same loaders/decoder, keeping PER-SAMPLE exact OCF so a glyph-clustered paired bootstrap z can be reported
(exp149c saved only means). No selection happens here: lambda* = 0.10 was fixed by exp149c's inner stage.

Important: exp149c decoded at tau 0.22 (exp85 Arm_B_iso), but the LIVE T1 (exp100_safe -> exp121) decodes with
per-mouse tau (mice1 0.16, mice2 0.12; siclink/exp100_safe/public_t1.py). So the candidate is evaluated against
BOTH: "shipped_tau" (the decision-relevant comparison) and "tau022" (exp149c's original setting, continuity).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import numpy as np

import scripts.run_exp149c_t1_shrink as c
from siclink.paired_gate import paired_sample_bootstrap_z

OUT = ROOT / "runs" / "exp149d_t1_shrink_z"
LAM = 0.10


SHIPPED_TAU = (0.16, 0.12)


def per_sample(fd, lam, cp, memo, taus):
    U = c.shrink(fd["U"], lam)
    labels = np.arange(340)
    out = {m: [] for m in c.MICE}
    for m, L in fd["blocks"]:
        picks = (c.posterior(L, taus[m]) @ U.T).argmax(1)
        out[c.MICE[m]].append(np.asarray(c.exact([picks], labels, fd["pix"], fd["imgs"], memo[m], cp), float).ravel())
    return {k: np.stack(v) for k, v in out.items()}   # mouse -> (4 blocks, 340)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cp = ProcessPoolExecutor(max_workers=4)
    rep = {}
    try:
        for f, forest in ((0, "exp40_expected_utility"), (4, "exp44_unseen_utility"), (5, "exp44_unseen_utility")):
            fd = c.load_fold(f, forest)
            memo = [np.full((340, 340), np.nan) for _ in range(2)]
            for tag, taus in (("shipped_tau", SHIPPED_TAU), ("tau022", (c.TAU, c.TAU))):
              a, b = per_sample(fd, LAM, cp, memo, taus), per_sample(fd, 0.0, cp, memo, taus)
              r = {}
              for m in c.MICE:
                  r[m] = dict(base=float(b[m].mean()), cand=float(a[m].mean()),
                              **paired_sample_bootstrap_z(a[m].mean(0), b[m].mean(0), seed=149))
              ca = np.concatenate([a[m] for m in c.MICE]).mean(0)   # per-glyph mean over 8 blocks
              cb = np.concatenate([b[m] for m in c.MICE]).mean(0)
              r["fold"] = dict(base=float(cb.mean()), cand=float(ca.mean()), **paired_sample_bootstrap_z(ca, cb, seed=149))
              rep.setdefault(tag, {})[f"f{f}"] = r
              print(tag, f, {k: (round(v['base'], 3), round(v['cand'] - v['base'], 3), round(v['z'], 2)) for k, v in r.items()}, flush=True)
    finally:
        cp.shutdown(wait=True)
    (OUT / "REPORT.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
