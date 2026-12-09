"""EXP183 — T2 self-training of the EXP122 metric net (Z term) on target-day pseudo-labels, on top of live EXP168.

Tag: TRANSDUCTIVE (unlabeled target-day spikes + the model's own pseudo-labels; docs/compliance.md).

Why: EXP168 (view rates) moved the LB and EXP182 (LDA templates) passed CV; both are target-day self-training of a
closed-form term. The ≥300k-param metric net (EXP122, gamma1 0.35) is the remaining T2 term trained only on source days.
Here it is fine-tuned on the target day with the same core_step loss, using confident pseudo-labels:
  1. L_live = EXP168 fixed setting on top of L_ship. Pseudo rows: top-rho rows by max posterior, one per glyph.
  2. Fine-tune a copy of the source-trained net for E epochs (lr 3e-4) on (target-day query, pseudo glyph) pairs,
     cross-fitted in two halves: a pseudo row is scored by the net fine-tuned on the other half; other rows by the
     mean of both halves' nets. Outer uses all 5 cached seeds (mean of residuals), inner one retrained net per cell.
  3. Z_st = row-z residual metric. Arms: st: L_live + a*add_evidence(L_base, Z_st); ctrl: same with the source net's Z.
Protocol: INNER (six mouse-day cells, nets retrained on two source days with the EXP122 seed/epoch lock and checked
against the cached inner Z) selects the setting by the worse mouse's mean inner gain (SELECT=maxmin, the EXP182
lesson; SELECT=mean available); advance if a self-training arm's mean inner gain >= +0.10; outer = one read.
CONFIRM=<setting> reads a fixed setting on the outer day only.

Usage (siclink-bci venv, MPS): FOLD=0 python scripts/run_exp183_t2_metric_self_train.py
"""
import copy
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")

import torch  # noqa: E402

import scripts.run_exp122_t2_crossday as r122  # noqa: E402
import scripts.run_exp168_t2_self_train as e168  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import Cfg, build, build_x10, fuse_t, tens  # noqa: E402
from scripts.run_exp152_t2_identifiers import CACHE_B, FOLD  # noqa: E402
from siclink.exp121_core.common import MICE, exact_png, fold_ctx, kernel_t2, load_train  # noqa: E402
from siclink.exp121_core.metric import DEV, Metric, core_step, neighbour_targets  # noqa: E402

G = 2408
LIVE = ("st", 0.4, 4.0, 2, 0.25)
RHOS = (0.4, 0.6)
EPOCHS = (2, 6)
LR = 3e-4
ALPHAS = (0.1, 0.25, 0.5)
ADVANCE, PASS_MEAN, PASS_FLOOR = 0.10, 0.30, -0.15
N_WORKERS = int(os.environ.get("N_WORKERS", "3"))
SELECT = os.environ.get("SELECT", "maxmin")
CONFIRM = os.environ.get("CONFIRM")
OUT = r122.RUNS / "exp183_t2_metric_self_train" / f"f{FOLD}" / (f"confirm_{CONFIRM}" if CONFIRM else SELECT)
assert int(r122.FOLD) == FOLD


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e183] {msg}", flush=True)


def zrow(x):
    x = np.asarray(x, np.float64)
    return ((x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-8)).astype(np.float32)


def new_net(Uu):
    hp = r122.HP
    return Metric(Uu, p_unit=hp["p_unit"], gain_sd=hp["gain_sd"], width=hp["width"], p_res=hp["p_res"]).to(DEV)


def finetune(net0, c, rows, labels, epochs, ink, nb, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = copy.deepcopy(net0)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=r122.HP["wd"])
    rows_t, lab_t = tens(np.asarray(rows, np.int64)), tens(np.asarray(labels, np.int64))
    first = last = None
    for _ in range(epochs):
        tot, n = 0.0, 0
        for b in torch.from_numpy(rng.permutation(len(rows))).to(DEV).split(512):
            reps = rng.permutation(4)[: (4 if rng.random() < 0.5 else 3)]
            g = lab_t[b]
            q = c.Q[rows_t[b]][:, tens(reps)].mean(1)
            loss = core_step(net, q, g, c.P, c.AP, c.bias, c.A, c.P[g], ink, *nb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
            n += 1
        first = tot / n if first is None else first
        last = tot / n
    net.eval()
    return net, (first, last)


def resid_np(net, c, ink):
    return r122.resid(net, c, ink).detach().cpu().double().numpy()


def z_selftrained(nets, c, rows, labels, epochs, ink, nb, seed):
    """Cross-fitted fine-tuned residual, averaged over the given source nets, then row-z."""
    half = np.arange(len(rows)) % 2 == 0
    acc, losses = np.zeros((G, G)), []
    for k, net0 in enumerate(nets):
        parts = []
        for h_i, h in enumerate((half, ~half)):
            ft, l = finetune(net0, c, rows[~h], labels[~h], epochs, ink, nb, seed + 10 * k + h_i)
            losses.append(l)
            parts.append((h, resid_np(ft, c, ink)))
        R = 0.5 * (parts[0][1] + parts[1][1])
        for h, Rh in parts:
            R[rows[h]] = Rh[rows[h]]
        acc += R
    return zrow(acc / len(nets)), losses


def candidates(nets, c, z_ship, L_live, L_base, U, ink, nb, keys=None):
    for a in ALPHAS:
        k = ("ctrl", 0, 0, a)
        if keys is None or k in keys:
            yield k, L_live + a * add_evidence(L_base, z_ship, None)
    P0, pred0 = e168.mbr(L_live, U)
    for rho, ep in itertools.product(RHOS, EPOCHS):
        for arm in ("st", "oracle"):
            ks = [(arm, rho, ep, a) for a in ALPHAS]
            if keys is not None and not any(k in keys for k in ks):
                continue
            rows, labels = e168.pseudo(P0, pred0, rho, truth=arm == "oracle")
            Z, losses = z_selftrained(nets, c, rows, labels, ep, ink, nb, seed=183)
            log(f"  {arm} rho{rho} ep{ep}: ft loss first/last {np.round(losses, 3).tolist()}")
            for k in ks:
                if keys is None or k in keys:
                    yield k, L_live + k[3] * add_evidence(L_base, Z, None)


def kstr(k):
    return f"{k[0]}_rho{k[1]}_ep{k[2]}_a{k[3]}"


def parse(s):
    arm, rho, ep, a = s.split("_")
    return arm, float(rho[3:]), int(ep[2:]), float(a[1:])


def mouse_feats(mouse, ctx):
    from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead  # noqa: E402
    ids = ctx["ids"]
    X, _ = build_x10(mouse, ctx, [0, 1, 2, 3], "r0123")
    X = [x.reshape(G, 4, -1) for x in X]
    sd = [x.std((0, 1)) for x in X]
    ref = np.mean(sd[:3], 0)
    Xs = [tens((x / np.maximum(s, 1e-6) * ref).astype(np.float32)) for x, s in zip(X, sd)]
    uw = [unit_w_dead(split_half_reliability(load_train(mouse, s)[0][ids].astype(np.float32)), 0.25)
          for s in [*ctx["train_sessions"], ctx["heldout_session"]]]
    return Xs, uw


def finish(rep, t0):
    OUT.mkdir(parents=True, exist_ok=True)
    rep["wall_s"] = time.time() - t0
    (OUT / "REPORT.json").write_text(json.dumps(rep, indent=2, default=float))
    log(f"verdict {rep['verdict']} ({rep['wall_s'] / 60:.1f} min)")


def main():
    t0 = time.time()
    C = build()
    ids, pix, memo = C["ids"], C["pix"], C["memo"]
    U = np.asarray(C["U2"], np.float32)
    nb = neighbour_targets(U)
    ctx = fold_ctx(FOLD)
    sessions = [*ctx["train_sessions"], ctx["heldout_session"]]
    kernel = kernel_t2(FOLD)
    H = tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    G1, G2 = e168.G1, e168.G2
    rep = {"experiment": "EXP183_T2_METRIC_SELF_TRAIN", "tag": "TRANSDUCTIVE", "fold": FOLD, "live": LIVE,
           "select": SELECT, "grid": {"rhos": RHOS, "epochs": EPOCHS, "lr": LR, "alphas": ALPHAS},
           "ALLOW_KAGGLE_SUBMIT": False}
    counts = {m: [load_train(m, s)[0][ids].sum(-1).astype(np.float32) for s in sessions] for m in MICE}
    feats = {m: mouse_feats(m, ctx) for m in MICE}

    if CONFIRM:
        best = parse(CONFIRM)
        assert best[0] == "st"
        rep["confirm"] = CONFIRM
        return outer(rep, best, C, U, nb, counts, feats, kernel, H, ink, ids, pix, memo, t0)

    cell, base = {}, {}
    for m in MICE:
        Xs, uw = feats[m]
        Uu = Xs[0].shape[-1] // 10
        e_star = torch.load(r122.CACHE / f"inner_{m}.pt", map_location="cpu", weights_only=False)["e_star"]
        for v in range(3):
            a_, b_ = [d for d in range(3) if d != v]
            cfgs = [Cfg(Xs, uw[a_], a_, [b_], [a_, b_], H), Cfg(Xs, uw[b_], b_, [a_], [a_, b_], H)]
            cv = Cfg(Xs, uw[v], v, [a_, b_], [a_, b_], H)
            net, hist, _ = r122.train(cfgs, Uu, 100 + v, e_star, ink, nb)
            assert hist[-1] < hist[0]
            z_src = zrow(resid_np(net, cv, ink))
            z_cache = C["ZIN"][m][v].detach().cpu().numpy()
            rcorr = float(np.mean(np.sum(z_src * z_cache, 1) / G))
            log(f"{m} v{v}: inner net retrained (E*={e_star}); mean row corr with cached Z {rcorr:.4f}")
            assert rcorr > 0.95, f"inner net does not reproduce cached Z ({rcorr})"
            L_ship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            L_base = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            L_live = e168.selftrain_L(e168.Day(counts[m], [a_, b_], v, kernel), L_ship, L_base, U, *LIVE[1:])
            _, p0 = e168.mbr(L_live, U)
            base[(m, v)] = float(exact_png(ids[p0], ids, pix, memo, n_workers=N_WORKERS).mean())
            for k, L in candidates([net], cv, z_src, L_live, L_base, U, ink, nb):
                _, p = e168.mbr(L, U)
                cell[(k, m, v)] = float(exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS).mean())
            best = max((x - base[(m, v)], kk) for (kk, mm, vv), x in cell.items() if (mm, vv) == (m, v) and kk[0] != "oracle")
            log(f"inner {m} v{v}: live {base[(m, v)]:.3f}; best non-oracle {best[0]:+.3f} {kstr(best[1])}")
            del net
            if DEV.type == "mps":
                torch.mps.empty_cache()
    keys = sorted({k for (k, _, _) in cell})
    gains = {k: float(np.mean([cell[(k, m, v)] - base[(m, v)] for m in MICE for v in range(3)])) for k in keys}
    per_mouse = {k: {m: float(np.mean([cell[(k, m, v)] - base[(m, v)] for v in range(3)])) for m in MICE} for k in keys}
    crit = (lambda k: gains[k]) if SELECT == "mean" else (lambda k: min(per_mouse[k].values()))
    best = max((k for k in keys if k[0] != "oracle"), key=lambda k: (round(crit(k), 9), -k[3]))
    rep["inner"] = {"base": {f"{m}_v{v}": x for (m, v), x in base.items()},
                    "gains": {kstr(k): g for k, g in gains.items()},
                    "per_mouse": {kstr(k): g for k, g in per_mouse.items()},
                    "best_oracle": max((g, kstr(k)) for k, g in gains.items() if k[0] == "oracle"),
                    "best_ctrl": max((g, kstr(k)) for k, g in gains.items() if k[0] == "ctrl"),
                    "selected": kstr(best), "selected_gain": gains[best]}
    log(f"inner selected {kstr(best)} gain {gains[best]:+.4f} per mouse {per_mouse[best]}; "
        f"ctrl {rep['inner']['best_ctrl']}; oracle {rep['inner']['best_oracle']}")
    if best[0] != "st" or gains[best] < ADVANCE:
        rep["verdict"] = "KILL_INNER_NO_ADVANCE"
        return finish(rep, t0)
    return outer(rep, best, C, U, nb, counts, feats, kernel, H, ink, ids, pix, memo, t0)


def outer(rep, best, C, U, nb, counts, feats, kernel, H, ink, ids, pix, memo, t0):
    from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402
    G1, G2 = e168.G1, e168.G2
    per, gm, ca, ba = {}, [], [], []
    for m in MICE:
        Xs, uw = feats[m]
        Uu = Xs[0].shape[-1] // 10
        ct = Cfg(Xs, uw[3], 3, [0, 1, 2], [0, 1, 2], H)
        nets = []
        for seed in r122.SEEDS:
            net = new_net(Uu)
            net.load_state_dict(torch.load(r122.CACHE / f"outer_{m}_s{seed}.pt", map_location="cpu",
                                           weights_only=False)["state"])
            net.eval()
            nets.append(net)
        z_src = zrow(np.mean([resid_np(n, ct, ink) for n in nets], 0))
        np.testing.assert_allclose(z_src, C["ZO"][m], atol=2e-3)
        L_ship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        _, ps = e168.mbr(L_ship, U)
        assert int((ps != np.load(CACHE_B / f"pred_T2_1_boosted_lda_{m}.npy")).sum()) == 0, f"preflight {m}"
        L_base = C["LB"][m].astype(np.float32)
        L_live = e168.selftrain_L(e168.Day(counts[m], [0, 1, 2], 3, kernel), L_ship, L_base, U, *LIVE[1:])
        L = dict(candidates(nets, ct, z_src, L_live, L_base, U, ink, nb, keys={best}))[best]
        _, pl = e168.mbr(L_live, U)
        _, pc = e168.mbr(L, U)
        s0 = exact_png(ids[pl], ids, pix, memo, n_workers=N_WORKERS)
        s1 = exact_png(ids[pc], ids, pix, memo, n_workers=N_WORKERS)
        g = float((s1 - s0).mean())
        gm.append(g)
        ca.append(np.asarray(s1, np.float64))
        ba.append(np.asarray(s0, np.float64))
        per[m] = dict(ocf_live=float(s0.mean()), ocf_sel=float(s1.mean()), gain=g, changed=int((pc != pl).sum()))
        log(f"outer {m}: live {s0.mean():.4f} selected {s1.mean():.4f} gain {g:+.4f}")
        del nets
        if DEV.type == "mps":
            torch.mps.empty_cache()
    z = paired_sample_bootstrap_z(np.concatenate(ca), np.concatenate(ba))
    rep["outer"] = dict(setting=kstr(best), per_mouse=per, mean_gain=float(np.mean(gm)), paired_bootstrap=z)
    rep["verdict"] = "PASS" if (np.mean(gm) >= PASS_MEAN and min(gm) >= PASS_FLOOR) else (
        "NONNEG" if min(gm) >= 0 else "KILL_OUTER")
    log(f"outer mean {np.mean(gm):+.4f} z {z.get('z')}")
    finish(rep, t0)


if __name__ == "__main__":
    main()
