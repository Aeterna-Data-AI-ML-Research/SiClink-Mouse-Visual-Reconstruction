"""EXP195a — T3 test-time averaging over response-window shifts on the shipped exp69 + exp70 stack.

Tag: TRANSDUCTIVE-free (each query trial is transformed on its own; no labels, no target-day statistics).
Decode-side: no model is retrained beyond the shipped deterministic exp69/exp70 refit (asserted exact).

CV block = mouse x train session (3 per mouse per fold), query = held-out repeat 4, gallery = all 2,408 seen
glyphs (the EXP166/EXP186 harness). For each variant the QUERY raster (25 x 10 ms) is transformed, then the
full T3 evidence chain is recomputed with all fitted parts frozen: exp69 episodes (time bank on the shipped
day profile, KRR view + time score -> base posterior, neural features -> Retriever posterior) and the exp70
union reranker (rescore). Templates, filters, networks and the ranker come from the unshifted training repeats.
Arms average log(revised) over variants, renormalise, and use the shipped per-row MBR decode
argmax(p @ utility.T):
  ctrl (k=0 with the same refit; the exp69 refit is no longer bit-exact vs the EXP166 cache, so
  every arm is compared with the refit's own k=0 and the refit-vs-shipped gap is logged), tta_shift3 (k -1..1), tta_shift5 (k -2..2), tta_width (w -1, 0, +1).
Protocol: fold 0 = selection (maxmin over the three arms: pooled > 0 and both mice >= 0 to advance);
fold 1 = read of the selected arm (all arms logged as diagnostics). Rule 1 pooled over folds in the report.
Paired glyph-clustered bootstrap (exp166 `stats`).

Usage (siclink-bci venv): python scripts/run_exp195a_t3_window_tta.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_exp166_t3_hungarian import (  # noqa: E402
    CACHE as C166, EXP70, N_SEEN, decode_mbr, fold_context, get_ranker, mouse_raw, open_memo, shipped_seed, stats,
)
from scripts.exp70_union_reranker import RUNS, episodes, eval_ocf_closed_bank, posterior, rescore, train_model  # noqa: E402
from scripts.run_exp192_t2_window_tta import transform  # noqa: E402

VARIANTS = {"k0": ("shift", 0), "k-1": ("shift", -1), "k1": ("shift", 1), "k-2": ("shift", -2), "k2": ("shift", 2),
            "w-1": ("width", -1), "w1": ("width", 1)}
ARMS = {"ctrl": ["k0"], "tta_shift3": ["k-1", "k0", "k1"], "tta_shift5": ["k-2", "k-1", "k0", "k1", "k2"],
        "tta_width": ["w-1", "k0", "w1"]}
NEW = [a for a in ARMS if a != "ctrl"]
OUT = RUNS / "exp195a_t3_window_tta"
MICE = ("mice1", "mice2")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e195a] {msg}", flush=True)


def variant_revised(ctx, mouse):
    """{variant: [3 x (n, n) log revised]} with the shipped exp69/exp70 models."""
    f = ctx["f"]
    raw, train = mouse_raw(ctx, mouse)
    model = get_ranker(ctx, mouse, train)
    net, _ = train_model(train, ctx["kernel"], ctx["ink"], shipped_seed(f, mouse))
    with np.load(C166 / f"revised_f{f}_{mouse}.npz") as z:
        cached = z["revised"]
    out = {}
    for name, (kind, k) in VARIANTS.items():
        queries = [transform(x[:, 3:4], kind, k) for x in raw]          # (n, 1, U, 25) per session
        logs = []
        for j, (q, g, base) in enumerate(episodes(train, queries, ctx["kernel"])):
            with torch.no_grad():
                other = posterior(net(q, g, ctx["ink"]).numpy(), .36)
            r, _ = rescore(model, base, other, q.numpy(), g.numpy())
            logs.append(np.log(np.maximum(r.astype(np.float64), 1e-30)))
        out[name] = logs
    agree = float(np.mean([(decode_mbr(np.exp(L), ctx["utility"]) == decode_mbr(cr, ctx["utility"])).mean()
                           for L, cr in zip(out["k0"], cached)]))
    return out, agree


def run_fold(f, arms):
    ctx = fold_context(f)
    n, ids = ctx["n"], ctx["ids"]
    assert n == N_SEEN
    memo = open_memo(f)
    truth_idx = np.tile(np.arange(n), 3)
    scores, hits, vhit, ship_agree = {}, {}, {}, {}
    for mouse in MICE:
        t0 = time.time()
        V, agree = variant_revised(ctx, mouse)
        ship_agree[mouse] = agree
        for name in VARIANTS:
            p = np.concatenate([decode_mbr(softmax(L, 1), ctx["utility"]) for L in V[name]])
            vhit[f"{name}|{mouse}"] = float((p == truth_idx).mean())
        preds = {}
        for arm in arms:
            preds[arm] = np.concatenate([decode_mbr(softmax(np.mean([V[v][j] for v in ARMS[arm]], 0), 1), ctx["utility"])
                                         for j in range(3)])
        with np.load(EXP70 / f"f{f}_{mouse}.npz") as z:
            shipped_score = float(z["score"].mean())
        for arm, p in preds.items():
            s = eval_ocf_closed_bank(ids[p], ids[truth_idx], ctx["pix"], memo, n_workers=4)
            scores[(arm, mouse)] = np.asarray(s, np.float32)
            hits[(arm, mouse)] = float((p == truth_idx).mean())
        np.savez_compressed(OUT / f"f{f}_{mouse}.npz", **{f"pred_{a}": ids[p] for a, p in preds.items()},
                            **{f"score_{a}": scores[(a, mouse)] for a in preds})
        log(f"f{f} {mouse}: refit ctrl vs shipped exp70: decode agreement {100 * agree:.1f}%, "
            f"OCF {scores[('ctrl', mouse)].mean():.3f} vs {shipped_score:.3f}")
        ship_agree[mouse] = dict(decode_agreement=agree, ctrl_ocf=float(scores[("ctrl", mouse)].mean()), shipped_ocf=shipped_score)
        log(f"f{f} {mouse} ({time.time() - t0:.0f}s): " +
            " ".join(f"{a} {scores[(a, mouse)].mean():.3f}/hit {100 * hits[(a, mouse)]:.2f}%" for a in arms) +
            " | single-variant hit " + " ".join(f"{v} {100 * vhit[f'{v}|{mouse}']:.2f}" for v in VARIANTS))
    res = {"refit_vs_shipped": ship_agree, "hit": {f"{a}|{m}": h for (a, m), h in hits.items()}, "variant_hit": vhit, "vs_ctrl": {}}
    for a in arms:
        if a == "ctrl":
            continue
        e = {m: stats(scores[(a, m)], scores[("ctrl", m)], n, seed=195 + f) for m in MICE}
        both = lambda arm: np.concatenate([scores[(arm, m)] for m in MICE])
        e["both"] = stats(both(a), both("ctrl"), n, seed=195 + f)
        res["vs_ctrl"][a] = {k: dict(delta=v["candidate"] - v["control"], z=v.get("z"), control=v["control"],
                                     candidate=v["candidate"]) for k, v in e.items()}
    (OUT / f"f{f}.json").write_text(json.dumps(res, indent=2))
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r0 = run_fold(0, list(ARMS))
    for a, v in r0["vs_ctrl"].items():
        log(f"f0 {a}: mice1 {v['mice1']['delta']:+.3f} mice2 {v['mice2']['delta']:+.3f} both {v['both']['delta']:+.3f} z {v['both']['z']:.2f}")
    key = lambda a: (min(r0["vs_ctrl"][a]["mice1"]["delta"], r0["vs_ctrl"][a]["mice2"]["delta"]), r0["vs_ctrl"][a]["both"]["delta"])
    sel = max(NEW, key=key)
    advance = r0["vs_ctrl"][sel]["both"]["delta"] > 0 and key(sel)[0] >= 0
    rep = dict(experiment="EXP195A_T3_WINDOW_TTA", arms=ARMS, variants=VARIANTS, selected=sel, advance=advance,
               fold0=r0, ALLOW_KAGGLE_SUBMIT=False)
    r1 = run_fold(1, list(ARMS))          # all arms read as diagnostics; decision on `sel` only
    rep["fold1"] = r1
    v = r1["vs_ctrl"][sel]
    worst = min(v["mice1"]["delta"], v["mice2"]["delta"])
    rep["verdict"] = ("KILL_F0" if not advance else
                      "PASS" if v["both"]["delta"] > 0 and (v["both"]["z"] or 0) >= 1.5 and worst >= -0.5 else
                      "WEAK_POSITIVE" if v["both"]["delta"] > 0 else "KILL_F1")
    rep["pooled"] = {a: dict(delta=(r0["vs_ctrl"][a]["both"]["delta"] + r1["vs_ctrl"][a]["both"]["delta"]) / 2,
                             f0=r0["vs_ctrl"][a]["both"]["delta"], f1=r1["vs_ctrl"][a]["both"]["delta"])
                     for a in NEW}
    rep["wall_min"] = round((time.time() - t0) / 60, 1)
    (OUT / "REPORT.json").write_text(json.dumps(rep, indent=2))
    for a in NEW:
        log(f"f1 {a}: both {r1['vs_ctrl'][a]['both']['delta']:+.3f} z {r1['vs_ctrl'][a]['both']['z']:.2f}")
    log(f"selected {sel} advance={advance} verdict {rep['verdict']} ({rep['wall_min']} min)")


if __name__ == "__main__":
    main()
