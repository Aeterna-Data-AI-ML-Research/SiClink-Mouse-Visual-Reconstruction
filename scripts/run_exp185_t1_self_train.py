#!/usr/bin/env python3
"""EXP185 — T1 target-session self-training of the unseen-candidate Poisson rates (per-block decode, as shipped).

Tag: TRANSDUCTIVE (unlabeled query spikes + the model's own pseudo-labels; docs/compliance.md).

T1 query structure (from scripts/run_exp84_v3.py + siclink/exp84_forward_v1_twin/v3_gallery.query_counts_for_bundle):
  fold f holds out 340 glyphs (`unseen` in .cache_tmp/exp84_v3/cache_decode_f{f}.npz). There are 8 blocks
  (msi = (mouse, session0..3)); each block has 340 queries = the held-out glyphs' responses on that session
  (4 repeats). Logit rows are queries, columns the 340 candidates in `unseen` order, truth[b, i] = column of query i.
  exp149c reorders rows so canonical row k is the query whose truth is k, i.e. glyph unseen[k]; so the canonical
  query k counts = load_train(mouse, session{si+1}).X[unseen[k]] summed over the 25 time bins -> (4, U).
  The other 2,408 glyphs on the same session are labelled ("seen").

Model (mirrors scripts/run_exp168_t2_self_train.py):
  source candidate rates  r_src = KRR(image kernel, seen glyphs' per-trial mean counts) predicted on the candidates;
  ctrl rates              r_ctrl = r_src * per-unit gain (query mean / r_src mean, clipped 0.25-4);
  self-training           top-rho confident rows by max posterior of the shipped logits (one row per candidate),
                          refit r = r_src * s + KRR_cc(residuals) + mean (candidate-candidate image kernel, ridge
                          lam*kappa), cross-fitted in two candidate halves (a pseudo row is never scored against rates
                          fitted with its own label's residuals);
  arm 'sess'              pseudo rows of this block only;
  arm 'pool'              pseudo rows of all 4 sessions of the mouse (same 340 candidates, same units), residuals
                          averaged per candidate, gain s per session;
  'oracle_*'              same rows, true labels (ceiling, never selectable).
  Fusion: L = L_ship + alpha * add_evidence(L_ship, gain_ll(query counts, rates, w), None).
  Decode: posterior(L, tau) @ U.T argmax, tau = shipped per mouse (0.16 / 0.12, siclink/exp100_safe/public_t1.py).

Protocol: inner = fold 0 (exp40 forest_f0 utility, as exp149c). Select (arm, rho, kappa, alpha) by the worse mouse's
mean (over its 4 blocks) gain over shipped; advance only if a self-training arm's selection gain >= +0.10 (mean
over mice). Outer = one read on folds 4 and 5 (exp44 forests) with paired per-glyph bootstrap z, per mouse.
PASS: fold mean >= +0.30 and each mouse >= -0.15 (exp149c rule), on both outer folds.
Preflight: at alpha 0 (shipped logits) and tau 0.22, the per-mouse block means reproduce exp149c STAGE1_ARM_B_ISO
within 0.5 OCF on folds 4 and 5 (fold 0 reported, not gated, as in exp149c). Sanity: ctrl-only rates must give
top-1 accuracy >= 5x chance on every block (catches a query/glyph misalignment).

Usage (siclink-bci venv): python scripts/run_exp185_t1_self_train.py   (SMOKE=1: fold 0, block 0 only)
ALLOW_KAGGLE_SUBMIT=False. Artifacts -> runs/exp185_t1_self_train/
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import numpy as np  # noqa: E402

import scripts.run_exp149c_t1_shrink as c  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp32_overnight import make_kernel, rich_features  # noqa: E402
from siclink.exp121_core.common import load_train  # noqa: E402
from siclink.exp28_krr_assign.features import krr, reliability, sqdist  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

N = 340
MICE = c.MICE
SHIPPED_TAU = (0.16, 0.12)
RHOS = (0.4, 0.6, 0.8)
KAPPAS = (1.0, 4.0)
ALPHAS = (0.1, 0.25, 0.5)
ADVANCE, PASS_FOLD, PASS_MOUSE = 0.10, 0.30, -0.15
N_WORKERS = min(int(os.environ.get("N_WORKERS", "3")), 3)
SMOKE = os.environ.get("SMOKE", "0") == "1"
OUT = ROOT / "runs" / "exp185_t1_self_train"
FORESTS = {0: "exp40_expected_utility", 4: "exp44_unseen_utility", 5: "exp44_unseen_utility"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e185] {msg}", flush=True)


def gain_ll(count, rate, w):
    rate = np.maximum(rate, 0.01)
    weighted = count * w
    return weighted @ np.log(rate).T - weighted.sum(1, keepdims=True) * np.log((rate * w).sum(1))


def decode(L, U, tau):
    P = c.posterior(L.astype(np.float32), tau)
    return P, (P @ U.T).argmax(1)


def pseudo(P, pred, rho, truth=False):
    """Top-rho rows by max posterior, one row per (pseudo or true) label."""
    lab = np.arange(N) if truth else pred
    rows, seen = [], set()
    for q in np.argsort(-P.max(1)):
        if int(lab[q]) in seen:
            continue
        seen.add(int(lab[q]))
        rows.append(int(q))
        if len(rows) >= int(rho * N):
            break
    rows = np.asarray(rows)
    return rows, lab[rows]


def t1_kernel(images, unseen):
    """make_kernel on seen (train) + unseen (candidates) images, plus the candidate-candidate kernel K_cc."""
    seen = np.setdiff1d(np.arange(len(images)), unseen)
    bank = np.concatenate([images[seen], images[unseen]]).astype("f") / 255
    f = rich_features(bank)
    ids, unk = np.arange(len(seen)), np.arange(len(seen), len(bank))
    kern = make_kernel(f, ids, unk)
    fs = (f - f[ids].mean(0)) / (f[ids].std(0) + 1e-6)
    gamma = 1 / (2 * np.median(sqdist(fs[ids], fs[ids])))
    np.testing.assert_allclose(np.exp(-gamma * sqdist(fs[unk], fs[ids])), kern["K_ct"], atol=1e-8)
    kern["K_cc"] = np.exp(-gamma * sqdist(fs[unk], fs[unk])).astype("d")
    return kern, seen


class Block:
    """One (mouse, session) block: source candidate rates, weights, canonical query counts."""

    def __init__(self, X, seen, unseen, kern):
        cnt = X.sum(-1).astype(np.float32)                      # (2748, 4, U)
        m = cnt[seen].mean(1)                                    # per-trial mean, seen glyphs
        self.r_src = krr(m, kern)[1]                             # (340, U) KRR prediction on candidates
        self.y = cnt[unseen].sum(1).astype(np.float64)           # (340, U) canonical query k = glyph unseen[k]
        self.n = cnt.shape[1]
        g = np.clip((self.y.mean(0) / self.n + 1e-3) / (self.r_src.mean(0) + 1e-3), 0.25, 4)
        self.r_ctrl = self.r_src * g
        self.w = reliability(m, cnt[seen][:, 0], kern, power=0.75)
        self.R_ctrl = gain_ll(self.y, self.r_ctrl, self.w).astype(np.float32)


def fit_rates(blocks, sets, kern, kappa, target):
    """Rates for blocks[target] from pseudo sets [(block_idx, rows, labels)], pooled residuals per candidate."""
    K, lam = kern["K_cc"], float(kern["lam"])
    gains = {}
    for b, rows, labels in sets:
        B = blocks[b]
        gains[b] = np.clip((B.y[rows] / B.n).sum(0) / np.maximum(B.r_src[labels].sum(0), 1e-6), 0.25, 4)
    if target not in gains:                                      # no pseudo rows of this block (not expected)
        B = blocks[target]
        gains[target] = np.clip((B.y.mean(0) / B.n + 1e-3) / (B.r_src.mean(0) + 1e-3), 0.25, 4)
    acc, cnt = {}, {}
    for b, rows, labels in sets:
        B = blocks[b]
        e = B.y[rows] / B.n - B.r_src[labels] * gains[b]
        for lab, ee in zip(labels, e):
            acc[int(lab)] = acc.get(int(lab), 0) + ee
            cnt[int(lab)] = cnt.get(int(lab), 0) + 1
    labs = np.array(sorted(acc))
    E = np.stack([acc[k] / cnt[k] for k in labs])
    mu = E.mean(0)
    a = np.linalg.solve(K[np.ix_(labs, labs)] + lam * kappa * np.eye(len(labs)), E - mu)
    B = blocks[target]
    return np.maximum(B.r_src * gains[target] + K[:, labs] @ a + mu, 0.01)


def r_term(blocks, sets, kern, kappa, target, halves):
    """Cross-fitted self-trained term for blocks[target]. halves: bool (340,) candidate split."""
    B = blocks[target]
    R = gain_ll(B.y, fit_rates(blocks, sets, kern, kappa, target), B.w)
    _, rows_t, labels_t = next(s for s in sets if s[0] == target)
    for h in (halves, ~halves):
        sub = [(b, r[~h[l]], l[~h[l]]) for b, r, l in sets]
        sub = [s for s in sub if len(s[1])]
        r_other = fit_rates(blocks, sub, kern, kappa, target)
        sel = h[labels_t]
        R[rows_t[sel]] = gain_ll(B.y[rows_t[sel]], r_other, B.w)
    return R.astype(np.float32)


def candidates(blocks, Ls, U, taus, kern, mouse_blocks, halves):
    """Yield (key, {block_idx: L}) for every arm/setting over the given blocks."""
    for a in ALPHAS:
        yield ("ctrl", 0, 0, a), {b: Ls[b] + a * add_evidence(Ls[b], blocks[b].R_ctrl, None) for b in Ls}
    P0 = {b: decode(Ls[b], U, taus[b]) for b in Ls}
    for rho, kappa in itertools.product(RHOS, KAPPAS):
        for truth in (False, True):
            ps = {b: pseudo(*P0[b], rho, truth=truth) for b in Ls}
            for mode in ("sess", "pool"):
                arm = ("oracle_" if truth else "") + mode
                R = {}
                for b in Ls:
                    if mode == "sess":
                        sets = [(b, *ps[b])]
                    else:
                        sets = [(bb, *ps[bb]) for bb in mouse_blocks[b]]
                    R[b] = r_term(blocks, sets, kern, kappa, b, halves)
                for a in ALPHAS:
                    yield (arm, rho, kappa, a), {b: Ls[b] + a * add_evidence(Ls[b], R[b], None) for b in Ls}


def kstr(k):
    return f"{k[0]}_rho{k[1]}_kap{k[2]}_a{k[3]}"


def load(f, block_ids=None):
    fd = c.load_fold(f, FORESTS[f])
    with np.load(ROOT / f".cache_tmp/exp84_v3/cache_decode_f{f}.npz") as z:
        msi, unseen = z["msi"], z["unseen"]
    images = ((np.load(ROOT / "data/official_dataset/train/pictures.npz")["images"] >= 128) * 255).astype("B")
    kern, seen = t1_kernel(images, unseen)
    bids = list(range(8)) if block_ids is None else list(block_ids)
    blocks, Ls, taus, mouse_of = {}, {}, {}, {}
    for b in bids:
        mi, si = int(msi[b, 0]), int(msi[b, 1])
        assert fd["blocks"][b][0] == mi
        X, _ = load_train(MICE[mi], f"session{si + 1}")
        blocks[b] = Block(X, seen, unseen, kern)
        del X
        Ls[b] = fd["blocks"][b][1].astype(np.float32)
        taus[b] = SHIPPED_TAU[mi]
        mouse_of[b] = mi
        top1 = float((blocks[b].R_ctrl.argmax(1) == np.arange(N)).mean())
        log(f"f{f} block {b} ({MICE[mi]} s{si + 1}): U={blocks[b].y.shape[1]} ctrl-only top1 {100 * top1:.2f}%")
        assert top1 >= 5.0 / N, f"ctrl-only top1 at chance on f{f} block {b}: query/glyph alignment broken"
    units = {mi: {blocks[b].y.shape[1] for b in bids if mouse_of[b] == mi} for mi in set(mouse_of.values())}
    assert all(len(v) == 1 for v in units.values()), f"unit count differs across sessions: {units}"
    mouse_blocks = {b: [bb for bb in bids if mouse_of[bb] == mouse_of[b]] for b in bids}
    return fd, blocks, Ls, taus, mouse_of, mouse_blocks, kern


def score(fd, Ls, mouse_of, U, taus, cp, memo):
    """Per-block exact OCF arrays (340,) keyed by block."""
    labels = np.arange(N)
    out = {}
    for b, L in Ls.items():
        _, picks = decode(L, U, taus[b])
        out[b] = np.asarray(c.exact([picks], labels, fd["pix"], fd["imgs"], memo[mouse_of[b]], cp), float).ravel()
    return out


def per_mouse(sc, mouse_of):
    return {MICE[m]: float(np.mean([sc[b].mean() for b in sc if mouse_of[b] == m])) for m in set(mouse_of.values())}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"experiment": "EXP185_T1_SELF_TRAIN", "tag": "TRANSDUCTIVE", "ALLOW_KAGGLE_SUBMIT": False,
           "grid": {"rhos": RHOS, "kappas": KAPPAS, "alphas": ALPHAS, "arms": ["ctrl", "sess", "pool"]},
           "taus": SHIPPED_TAU, "smoke": SMOKE}
    halves = np.random.default_rng(185).permutation(N) % 2 == 0
    cp = ProcessPoolExecutor(max_workers=N_WORKERS)
    try:
        if not SMOKE:   # ---- preflight (exp149c): shipped logits at tau 0.22 reproduce stage-1 references
            rep["preflight"] = {}
            for f in (4, 5):
                fd = c.load_fold(f, FORESTS[f])
                memo = [np.full((N, N), np.nan) for _ in range(2)]
                base = c.score_fold(fd, 0.0, cp, memo)
                err = {m: base[m] - c.STAGE1_ARM_B_ISO[f][m] for m in MICE}
                rep["preflight"][f"f{f}"] = {"observed": base, "err": err}
                log(f"preflight f{f} tau0.22 alpha0: {base} err {err}")
                assert all(abs(v) <= 0.5 for v in err.values()), f"preflight f{f} failed: {err}"

        # ---- INNER: fold 0
        fd, blocks, Ls, taus, mouse_of, mouse_blocks, kern = load(0, [0] if SMOKE else None)
        U = fd["U"]
        memo = [np.full((N, N), np.nan) for _ in range(2)]
        base = score(fd, Ls, mouse_of, U, taus, cp, memo)
        bm = per_mouse(base, mouse_of)
        log(f"inner f0 shipped (tau {SHIPPED_TAU}): {bm}")
        cell = {}
        for k, Lk in candidates(blocks, Ls, U, taus, kern, mouse_blocks, halves):
            sc = score(fd, Lk, mouse_of, U, taus, cp, memo)
            cell[k] = {m: v - bm[m] for m, v in per_mouse(sc, mouse_of).items()}
            if SMOKE and k[3] == ALPHAS[-1]:
                log(f"  smoke {kstr(k)}: gain {cell[k]}")
        mice_here = sorted(bm)
        gains = {k: float(np.mean([v[m] for m in mice_here])) for k, v in cell.items()}
        worst = {k: float(min(v[m] for m in mice_here)) for k, v in cell.items()}
        sel_keys = [k for k in cell if not k[0].startswith("oracle")]
        best = max(sel_keys, key=lambda k: (round(worst[k], 9), -k[3]))
        rep["inner"] = {"shipped": bm, "per_mouse": {kstr(k): v for k, v in cell.items()},
                        "gains": {kstr(k): g for k, g in gains.items()},
                        "best_ctrl": max((g, kstr(k)) for k, g in gains.items() if k[0] == "ctrl"),
                        "best_oracle": max((g, kstr(k)) for k, g in gains.items() if k[0].startswith("oracle")),
                        "selected": kstr(best), "selected_gain": gains[best], "selected_worst_mouse": worst[best]}
        top = sorted(sel_keys, key=lambda k: -worst[k])[:8]
        for k in top:
            log(f"  inner {kstr(k)}: {cell[k]} mean {gains[k]:+.3f}")
        log(f"inner selected {kstr(best)} worst-mouse {worst[best]:+.4f} mean {gains[best]:+.4f}; "
            f"ctrl {rep['inner']['best_ctrl']}; oracle {rep['inner']['best_oracle']}")
        del blocks
        if SMOKE:
            rep["verdict"] = "SMOKE_ONLY"
        elif best[0] not in ("sess", "pool") or gains[best] < ADVANCE:
            rep["verdict"] = "KILL_INNER_NO_ADVANCE"
        else:
            rep["outer"] = {}
            ok_all = True
            for f in (4, 5):
                fd, blocks, Ls, taus, mouse_of, mouse_blocks, kern = load(f)
                U = fd["U"]
                memo = [np.full((N, N), np.nan) for _ in range(2)]
                s0 = score(fd, Ls, mouse_of, U, taus, cp, memo)
                Lsel = dict(candidates(blocks, Ls, U, taus, kern, mouse_blocks, halves))[best]
                s1 = score(fd, Lsel, mouse_of, U, taus, cp, memo)
                r = {}
                for m in range(2):
                    bb = [b for b in s0 if mouse_of[b] == m]
                    a1, a0 = np.mean([s1[b] for b in bb], 0), np.mean([s0[b] for b in bb], 0)
                    r[MICE[m]] = dict(base=float(a0.mean()), sel=float(a1.mean()), gain=float((a1 - a0).mean()),
                                      changed=int(sum((decode(Lsel[b], U, taus[b])[1] != decode(Ls[b], U, taus[b])[1]).sum() for b in bb)),
                                      **paired_sample_bootstrap_z(a1, a0, seed=185))
                a1 = np.mean([s1[b] for b in s0], 0)
                a0 = np.mean([s0[b] for b in s0], 0)
                r["fold"] = dict(base=float(a0.mean()), sel=float(a1.mean()), gain=float((a1 - a0).mean()),
                                 **paired_sample_bootstrap_z(a1, a0, seed=185))
                ok = r["fold"]["gain"] >= PASS_FOLD and min(r[m]["gain"] for m in MICE) >= PASS_MOUSE
                r["pass"] = bool(ok)
                ok_all = ok_all and ok
                rep["outer"][f"f{f}"] = r
                log(f"outer f{f}: " + "; ".join(f"{m} {r[m]['base']:.3f}->{r[m]['sel']:.3f} {r[m]['gain']:+.3f} "
                                                 f"(chg {r[m]['changed']}, z {r[m].get('z', float('nan')):.2f})" for m in MICE)
                    + f"; fold {r['fold']['gain']:+.3f} z {r['fold'].get('z', float('nan')):.2f} pass {ok}")
                del blocks
            gm = [rep["outer"][f"f{f}"][m]["gain"] for f in (4, 5) for m in MICE]
            rep["verdict"] = "PASS" if ok_all else ("NONNEG" if min(gm) >= 0 else "KILL_OUTER")
    finally:
        cp.shutdown(wait=True)
    rep["wall_s"] = time.time() - t0
    name = "REPORT_smoke.json" if SMOKE else "REPORT.json"
    (OUT / name).write_text(json.dumps(rep, indent=1, default=float))
    log(f"verdict {rep['verdict']} ({rep['wall_s'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
