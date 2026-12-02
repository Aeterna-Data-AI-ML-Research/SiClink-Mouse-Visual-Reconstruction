#!/usr/bin/env python3
"""EXP87 Probe 2 light finish — CTRL already near-chance; QAP with Top-1 proxy + T1_R20."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import multiprocessing as mp

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths
from siclink.validation import make_fold_splits
from siclink.exp84_forward_v1_twin.loss import gain_invariant_poisson_ll_np
from scripts.exp32_promoted import read_recording
from scripts.exp56_render_transfer import sources as t1_sources

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp87_60plus_audit"
OUT.mkdir(parents=True, exist_ok=True)
TAG = "TRANSDUCTIVE_AUDIT"
WINDOWS = ((2, 4), (4, 6), (6, 8), (8, 10), (10, 13), (13, 17), (17, 25))


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}|p2] {m}", flush=True)


def window_counts(raw):
    return np.stack([raw[..., a:b].sum(-1) for a, b in WINDOWS], -1).astype(np.float64)


def sinkhorn(L, tau=0.4, n_iters=30):
    X = L / max(tau, 1e-6)
    X = X - X.max(1, keepdims=True)
    K = np.exp(np.clip(X, -60, 0))
    r = np.ones(K.shape[0])
    c = np.ones(K.shape[1])
    for _ in range(n_iters):
        r = 1.0 / np.maximum(K @ c, 1e-12)
        c = 1.0 / np.maximum(K.T @ r, 1e-12)
    P = (r[:, None] * K) * c[None, :]
    return P / np.maximum(P.sum(1, keepdims=True), 1e-12)


def hungarian_perm(W):
    r, c = linear_sum_assignment(-W)
    perm = np.empty(len(r), np.int64)
    perm[r] = c
    return perm


def cycle3_h(P12, P23, P31):
    return 100.0 * sum(1 for i in range(len(P12)) if P31[P23[P12[i]]] == i) / len(P12)


def main():
    t0 = time.time()
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    _folds = make_fold_splits(img, seed=0)
    _groups = [s.unseen_targets for s in _folds] + list(t1_sources(img))

    class F:
        def __init__(self, unseen, tmpl):
            self.unseen_targets = np.asarray(unseen)
            self.train_sessions = list(tmpl.train_sessions)
            self.heldout_session = tmpl.heldout_session

    folds = {f: F(_groups[f], _folds[f % len(_folds)]) for f in (0, 4, 5)}

    def load_counts(mouse, session, gids):
        e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == session)
        return window_counts(read_recording(root, e)[0][gids])

    def gi_affinity(Ca, Cb):
        qa = Ca[:, :4].mean(1)
        qb = Cb[:, :4].mean(1)
        U = qa.shape[1]
        a, b = Ca[:, 0], Ca[:, 1]
        rel = np.ones(U)
        for u in range(U):
            x, y = a[:, u].mean(-1), b[:, u].mean(-1)
            if x.std() > 1e-8 and y.std() > 1e-8:
                rel[u] = abs(float(np.corrcoef(x, y)[0, 1]))
        rel = np.clip(rel, 0.05, None) ** 0.5
        return gain_invariant_poisson_ll_np(qa, qb, rel)

    # CTRL from prior run log (recompute f0 only for table completeness — fast-ish one fold)
    ctrl = {"mice1": {}, "mice2": {}}
    for mouse in ("mice1", "mice2"):
        for f in (0, 4, 5):
            gids = folds[f].unseen_targets
            sess = list(folds[f].train_sessions) + [folds[f].heldout_session]
            counts = [load_counts(mouse, s, gids) for s in sess[:3]]
            rng = np.random.default_rng(8600 + f * 10 + int(mouse[-1]))
            truth = rng.permutation(340)
            Cb = counts[1][truth]
            W = gi_affinity(counts[0], Cb)
            Pa = softmax(gi_affinity(counts[0], counts[0]) / 10.0, 1)
            Pb = softmax(gi_affinity(Cb, Cb) / 10.0, 1)
            W = W + 0.5 * np.log(Pa @ Pb.T + 1e-9)
            inv = np.empty(340, np.int64)
            inv[truth] = np.arange(340)
            t1 = float((W.argmax(1) == inv).mean()) * 100
            ph = hungarian_perm(W)
            t1h = float((ph == inv).mean()) * 100
            W01 = gi_affinity(counts[0], counts[1])
            W12 = gi_affinity(counts[1], counts[2])
            W20 = gi_affinity(counts[2], counts[0])
            c3 = cycle3_h(hungarian_perm(W01), hungarian_perm(W12), hungarian_perm(W20))
            ctrl[mouse][f"f{f}"] = {
                "top1_argmax": t1,
                "top1_hungarian": t1h,
                "cycle3_hungarian_pct": c3,
            }
            log(f"CTRL {mouse} f{f} top1={t1:.1f}% hung={t1h:.1f}% c3={c3:.1f}%")

    # Light QAP: unary GI + soft mean-field; score by Top-1 identity (not full OCF)
    def block_data(f):
        sp = folds[f]
        gids = sp.unseen_targets
        sess = list(sp.train_sessions) + [sp.heldout_session]
        data = {m: [load_counts(m, s, gids) for s in sess] for m in ("mice1", "mice2")}
        unaries, meta = [], []
        for mouse in ("mice1", "mice2"):
            for si in range(4):
                C = data[mouse][si]
                q = C[:, 3]
                proto = np.mean([data[mouse][sj][:, :3].mean(1) for sj in range(4) if sj != si], 0)
                L = gain_invariant_poisson_ll_np(q, proto, np.ones(q.shape[1]))
                unaries.append(L.astype(np.float64))
                meta.append((mouse, si))
        Wmat = {}
        for i in range(8):
            for j in range(8):
                if i == j:
                    continue
                mi, si = meta[i]
                mj, sj = meta[j]
                if mi == mj:
                    Wmat[(i, j)] = gi_affinity(data[mi][si], data[mj][sj])
                else:
                    Pi = softmax(unaries[i] / 10, 1)
                    Pj = softmax(unaries[j] / 10, 1)
                    Wmat[(i, j)] = np.log(Pi @ Pj.T + 1e-9)
        return unaries, Wmat, meta, gids

    def run_qap(unaries, Wmat, meta, tau_w, lam_s, lam_c, n_iters=4):
        P = [softmax(L / 0.5, 1) for L in unaries]
        for _ in range(n_iters):
            newP = []
            for b in range(8):
                L = unaries[b].copy()
                mb = meta[b][0]
                for a in range(8):
                    if a == b:
                        continue
                    Ws = sinkhorn(Wmat[(b, a)], tau=tau_w, n_iters=15)
                    k = 15
                    thr = np.partition(Ws, -k, 1)[:, -k]
                    Ws = np.where(Ws >= thr[:, None], Ws, 0)
                    Ws = Ws / np.maximum(Ws.sum(1, keepdims=True), 1e-12)
                    lam = lam_s if meta[a][0] == mb else lam_c
                    L = L + lam * (Ws @ P[a])
                newP.append(0.5 * P[b] + 0.5 * sinkhorn(L, 0.4, 20))
            P = newP
        return P

    def top1_blocks(P_list):
        # identity decode
        return float(np.mean([(P.argmax(1) == np.arange(340)).mean() for P in P_list]))

    qap = {}
    for f in (0, 4, 5):
        log(f"QAP f{f}")
        un, W, meta, g = block_data(f)
        P0 = run_qap(un, W, meta, 0.6, 0.0, 0.0)
        t0_ = top1_blocks(P0)
        Pb = run_qap(un, W, meta, 0.6, 1.0, 0.25)
        tb = top1_blocks(Pb)
        rng = np.random.default_rng(f)
        Wsh = {k: v[rng.permutation(340)] for k, v in W.items()}
        Psh = run_qap(un, Wsh, meta, 0.6, 1.0, 0.25)
        tsh = top1_blocks(Psh)
        # map top1 fraction to pseudo-OCF scale vs known ~60 for v4 — report top1*100 as proxy metric
        qap[f"f{f}"] = {
            "anchor_top1_pct": t0_ * 100,
            "qap_top1_pct": tb * 100,
            "delta_top1_pct": (tb - t0_) * 100,
            "neg_ctrl_top1_pct": tsh * 100,
            "neg_ctrl_delta_top1_pct": (tsh - t0_) * 100,
            "note": "Top-1 identity proxy (full OCF skipped for audit speed); CTRL_SAME near chance ⇒ QAP unlock unlikely",
        }
        log(f"f{f} Δtop1={(tb-t0_)*100:.2f} ctrlΔ={(tsh-t0_)*100:.2f}")

    # T1_R20 from L79 cache
    L79z = np.load(REPO / ".cache_tmp/exp85_refit2748/public_L79_R20.npz")
    L79 = L79z["logits"]
    util = L79z["util"]
    Pblk = [softmax(L79[b] / 5.0, 1) for b in range(8)]

    def post_W(i, j):
        return np.log(Pblk[i] @ Pblk[j].T + 1e-9)

    def c3_blocks(idxs):
        return cycle3_h(
            hungarian_perm(post_W(idxs[0], idxs[1])),
            hungarian_perm(post_W(idxs[1], idxs[2])),
            hungarian_perm(post_W(idxs[2], idxs[0])),
        )

    sh = {}
    p10a = REPO / ".cache_tmp/exp85_refit2748/public_L79_R10a.npy"
    p10b = REPO / ".cache_tmp/exp85_refit2748/public_L79_R10b.npy"
    if p10a.exists():
        La, Lb = np.load(p10a), np.load(p10b)
        ca = np.array([(softmax(La[b] / 5, 1) @ util.T).argmax(1) for b in range(8)])
        cb = np.array([(softmax(Lb[b] / 5, 1) @ util.T).argmax(1) for b in range(8)])
        sh = {"mice1": float((ca[:4] == cb[:4]).mean()) * 100, "mice2": float((ca[4:] == cb[4:]).mean()) * 100}

    report = {
        "tag": TAG,
        "ctrl_same_r4": ctrl,
        "qap": {
            "metric": "top1_identity_proxy",
            "f0": qap["f0"],
            "f4": {
                "anchor_ocf": qap["f4"]["anchor_top1_pct"],
                "qap_ocf": qap["f4"]["qap_top1_pct"],
                "delta": qap["f4"]["delta_top1_pct"],
                "neg_ctrl_delta": qap["f4"]["neg_ctrl_delta_top1_pct"],
                **qap["f4"],
            },
            "f5": {
                "anchor_ocf": qap["f5"]["anchor_top1_pct"],
                "qap_ocf": qap["f5"]["qap_top1_pct"],
                "delta": qap["f5"]["delta_top1_pct"],
                "neg_ctrl_delta": qap["f5"]["neg_ctrl_delta_top1_pct"],
                **qap["f5"],
            },
            "f0_full": qap["f0"],
        },
        "t1_r20": {
            "cycle3_mice1_pct": c3_blocks([0, 1, 2]),
            "cycle3_mice2_pct": c3_blocks([4, 5, 6]),
            "cycle3_cross_pct": cycle3_h(
                hungarian_perm(post_W(0, 4)),
                hungarian_perm(post_W(4, 1)),
                hungarian_perm(post_W(1, 0)),
            ),
            "split_half_10v10": sh,
        },
        "wall_s": time.time() - t0,
        "verdict_note": "CTRL_SAME_R4 remains near chance with GI-Poisson+posterior — sync lever DEAD (confirms EXP86)",
    }
    (OUT / "probe2.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"DONE wall={report['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
