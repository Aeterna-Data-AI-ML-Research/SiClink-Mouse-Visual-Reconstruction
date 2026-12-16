"""FAB-04 fold check: does pooling a mouse's four sessions through label-free links raise Task 1 OCF?

Validation folds have 4 trials per session, public Task 1 has 20. Decoder evidence per session
is about equally strong in both (per-session top-1 near 0.7 for mice1), but query-to-query
links are not: at 4 trials the neural similarity links 6 % of pairs, at 20 trials about 65 %.
So the fold keeps its real decoder evidence and its real neural similarity, and a known amount
of truth is added to the similarity until the pairwise link accuracy equals a chosen level.
Everything downstream (soft links, message passing, decode, exact OCF) is the real pipeline.

    FAB_FOLD=4 python -B -m fab.fab04_fold tune     # top-1 only, picks settings
    FAB_FOLD=5 python -B -m fab.fab04_fold read     # exact OCF at the frozen settings
"""
from __future__ import annotations

import json
import sys

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B
from fab import fab04_chain as C
from fab import fab04_pool as P

OUT = B.OUT.parent / "fab04_chain"
LEVELS = (0.5, 0.65, 0.8)
FROZEN = OUT / "frozen.json"


def fold_inputs(mi, m, alpha, render):
    """Per-session fused logits and R4 query means of one mouse, rows in glyph order."""
    c, fd, unseen = B.shipped(B.FOLD)
    cnn = np.load(B.OUT / f"cnn{'_render' if render else ''}_f{B.FOLD}_{m}.npy")
    logits = [B.fuse(fd["blocks"][mi * 4 + s][1].astype(np.float64), cnn[s], alpha) for s in range(4)]
    z_unseen = B.fold_data(m)[-1].astype(np.float64)
    return c, fd, logits, z_unseen


def sims_at(z, level, rng):
    """Real R4 similarity plus just enough truth for the pairwise Hungarian link accuracy to reach `level`."""
    base = P.similarity(z)
    eye, out, got = np.eye(z.shape[1]), [[None] * 4 for _ in range(4)], []
    for s in range(4):
        for t in range(4):
            if s == t:
                continue
            lo, hi = 0.0, 2.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                acc = (C.hungarian(base[s][t] + mid * eye) == np.arange(len(eye))).mean()
                lo, hi = (mid, hi) if acc < level else (lo, mid)
            out[s][t] = base[s][t] + hi * eye
            got.append((C.hungarian(out[s][t]) == np.arange(len(eye))).mean())
    return out, float(np.mean(got))


def run(level, alpha, render, settings, score=False):
    rng = np.random.default_rng(404)
    rows = {}
    scorer = None
    for mi, m in enumerate(B.MICE):
        c, fd, logits, z = fold_inputs(mi, m, alpha, render)
        tau = B.SHIPPED_TAU[mi]
        base = [c.posterior(x, tau).astype(np.float64) for x in logits]
        arms = dict(per_session=base, oracle_pooled=[c.posterior(np.mean(logits, 0), settings["tau_pool"]).astype(np.float64)] * 4)
        if level is not None:
            link, acc = sims_at(z, level, rng)
            arms["chain_pooled"] = P.pool(base, link, accuracy=acc, **settings["pool"])
        for name, post in arms.items():
            picks = [(p @ fd["U"].T).argmax(1) for p in post]
            top1 = float(np.mean([p.argmax(1) == np.arange(340) for p in post]))
            ocf = None
            if score:
                scorer = scorer or B.Scorer(c, fd, B.FOLD)
                ocf = np.asarray(c.exact(picks, np.arange(340), fd["pix"], fd["imgs"], scorer.memo, scorer.pool), float)   # (4, 340)
            rows.setdefault(name, {})[m] = dict(top1=top1, ocf=ocf)
    if scorer is not None:
        np.save(scorer.path, scorer.memo)
        scorer.close()
    return rows


def stage_tune():
    assert B.FOLD == 4
    OUT.mkdir(parents=True, exist_ok=True)
    best, table = None, []
    for rounds in (1, 2, 3):
        for lam in (0.5, 1.0):
            for conf in (0.8, 1.0):
                settings = dict(tau_pool=0.08, pool=dict(rounds=rounds, lam=lam, confidence=conf))
                acc = {lv: run(lv, 1.5, True, settings)["chain_pooled"] for lv in LEVELS}
                mean = float(np.mean([acc[lv][m]["top1"] for lv in LEVELS for m in B.MICE]))
                table.append(dict(rounds=rounds, lam=lam, confidence=conf, mean_top1=mean,
                                  **{f"link{lv}": [round(acc[lv][m]["top1"], 3) for m in B.MICE] for lv in LEVELS}))
                B.log(json.dumps(table[-1]))
                if best is None or mean > best[0]:
                    best = (mean, settings)
    ref = run(None, 1.5, True, best[1])
    FROZEN.write_text(json.dumps(dict(settings=best[1], tuned_on="fold 4 top-1, render-input CNN", table=table,
                                      per_session_top1={m: ref["per_session"][m]["top1"] for m in B.MICE},
                                      oracle_top1={m: ref["oracle_pooled"][m]["top1"] for m in B.MICE}), indent=1))
    B.log(f"frozen {best[1]} mean top-1 {best[0]:.3f}; per-session {[round(ref['per_session'][m]['top1'], 3) for m in B.MICE]} "
          f"oracle {[round(ref['oracle_pooled'][m]['top1'], 3) for m in B.MICE]}")


def stage_read():
    from siclink.paired_gate import paired_sample_bootstrap_z
    settings = json.loads(FROZEN.read_text())["settings"]
    out = {}
    for level in LEVELS:
        rows = run(level, 1.5, True, settings, score=True)
        glyph = {k: np.mean([rows[k][m]["ocf"].mean(0) for m in B.MICE], 0) for k in rows}          # per glyph, both mice
        z = paired_sample_bootstrap_z(glyph["chain_pooled"], glyph["per_session"], seed=404)
        out[f"link{level}"] = dict(
            per_session=float(glyph["per_session"].mean()), chain_pooled=float(glyph["chain_pooled"].mean()),
            oracle_pooled=float(glyph["oracle_pooled"].mean()), delta=z["delta_mean"], z=z["z"],
            by_mouse={k: [float(rows[k][m]["ocf"].mean()) for m in B.MICE] for k in rows},
            top1={k: [rows[k][m]["top1"] for m in B.MICE] for k in rows})
        B.log(f"f{B.FOLD} link accuracy {level}: per-session {out[f'link{level}']['per_session']:.3f} -> chain-pooled "
              f"{out[f'link{level}']['chain_pooled']:.3f} ({z['delta_mean']:+.3f}, z {z['z']:.2f}); oracle {out[f'link{level}']['oracle_pooled']:.3f}")
    (OUT / f"read_f{B.FOLD}.json").write_text(json.dumps(dict(fold=B.FOLD, settings=settings, reads=out,
                                                                 note="links: real R4 similarity plus injected truth to the stated pairwise accuracy"), indent=1))


if __name__ == "__main__":
    globals()[f"stage_{sys.argv[1]}"]()
