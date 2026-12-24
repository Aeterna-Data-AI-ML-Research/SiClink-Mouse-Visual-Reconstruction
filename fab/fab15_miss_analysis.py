"""FAB-15 (CPU): where fused beats shipped on outer folds — honest R4 path for deployment hints."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B

assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"
assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"

OUT = Path("fab/runs/fab15_miss")
ALPHA, TAU = 1.5, (0.12, 0.12)


def fold_picks(f):
    B.FOLD = f
    c, fd, _ = B.shipped(f)
    sc = B.Scorer(c, fd, f)
    rows = []
    try:
        for mi, m in enumerate(B.MICE):
            cnn = np.load(B.OUT / f"cnn_render_f{f}_{m}.npy")
            for s in range(4):
                sh = fd["blocks"][mi * 4 + s][1].astype(np.float64)
                Lf = B.fuse(sh, cnn[s], ALPHA)
                ps = (c.posterior(sh, TAU[mi]) @ fd["U"].T).argmax(1)
                pf = (c.posterior(Lf, TAU[mi]) @ fd["U"].T).argmax(1)
                for arm, pick in (("shipped", ps), ("fused", pf)):
                    oc = np.asarray(c.exact([pick], np.arange(340), fd["pix"], fd["imgs"], sc.memo, sc.pool), float).ravel()
                    for q in range(340):
                        rows.append(dict(fold=f, mouse=m, session=s, q=q, arm=arm, pick=int(pick[q]), ocf=float(oc[q]),
                                         agree_ship_fused=bool(ps[q] == pf[q])))
        return rows, sc
    finally:
        sc.close()


def stage_run():
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for f in B.OUTER_FOLDS:
        rows, _ = fold_picks(f)
        all_rows.extend(rows)
    # pivot shipped vs fused OCF per (fold,mouse,session,q)
    by = {}
    for r in all_rows:
        key = (r["fold"], r["mouse"], r["session"], r["q"])
        by.setdefault(key, {})[r["arm"]] = r
    deltas = []
    for key, d in by.items():
        if "shipped" in d and "fused" in d:
            deltas.append(dict(key=key, delta=d["fused"]["ocf"] - d["shipped"]["ocf"],
                               ship_pick=d["shipped"]["pick"], fuse_pick=d["fused"]["pick"],
                               changed=d["shipped"]["pick"] != d["fused"]["pick"]))
    arr = np.array([x["delta"] for x in deltas])
    changed = [x for x in deltas if x["changed"]]
    summary = dict(
        n_queries=len(deltas),
        n_changed=len(changed),
        mean_delta=float(arr.mean()),
        fused_wins=int((arr > 0).sum()),
        fused_hurts=int((arr < 0).sum()),
        big_win=int((arr >= 10).sum()),
        big_hurt=int((arr <= -10).sum()),
        by_mouse={m: dict(mean_delta=float(np.mean([x["delta"] for x in deltas if x["key"][1] == m])),
                          frac_changed=float(np.mean([x["changed"] for x in deltas if x["key"][1] == m])))
                  for m in B.MICE},
    )
    summary["hurt_when_changed"] = float(np.mean([x["delta"] for x in changed if x["delta"] < 0])) if any(x["delta"] < 0 for x in changed) else 0.0
    summary["gain_when_changed"] = float(np.mean([x["delta"] for x in changed if x["delta"] > 0])) if any(x["delta"] > 0 for x in changed) else 0.0
    hurts = [x for x in changed if x["delta"] < 0]
    summary["ship_wins_when_changed"] = dict(
        n=len(hurts),
        mean_hurt=float(np.mean([x["delta"] for x in hurts])) if hurts else 0.0,
        by_session={str(s): dict(n=int(sum(1 for x in hurts if x["key"][2] == s)),
                                  mean=float(np.mean([x["delta"] for x in hurts if x["key"][2] == s])))
                    for s in range(4)},
        by_mouse={m: dict(n=int(sum(1 for x in hurts if x["key"][1] == m)),
                          mean=float(np.mean([x["delta"] for x in hurts if x["key"][1] == m])))
                  for m in B.MICE},
    )
    (OUT / "miss_summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "deltas.json").write_text(json.dumps(deltas[:500], indent=1))  # sample
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    stage_run()