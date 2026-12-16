"""FAB-04 truth-based checks with real links (no injected truth). Validation folds, 4 trials per session.

    FAB_FOLD=4 python -B -m fab.fab04_real_links worlds   # sub-galleries of G glyphs: real links reach 0.2-0.33
    FAB_FOLD=4 python -B -m fab.fab04_real_links cross    # pool one decoder, compare with the other left per-session
    FAB_FOLD=4 python -B -m fab.fab04_real_links profile  # links from the evidence profile instead of raw activity
"""
from __future__ import annotations

import sys

import numpy as np

import fab.cleanroom  # noqa: F401
import fab.fab02_t1_shipped_fusion as B
from fab import fab04_chain as C
from fab import fab04_fold as FF
from fab import fab04_pool as P

GRID = ((0.3, 1), (1.0, 1), (1.0, 3))


def pairs(n=4):
    return [(s, t) for s in range(n) for t in range(n) if s != t]


def link_accuracy(sim):
    return float(np.mean([C.hungarian(sim[s][t]) == np.arange(len(sim[s][t])) for s, t in pairs()]))


def decoder_agreement(sim, posteriors):
    """Share of neural one-to-one links that equal the link implied by the decoder (same decoded column in
    both sessions), the precision of those agreed links, and the accuracy of the decoder links (rows in truth order)."""
    G = len(posteriors[0])
    dec = [C.hungarian(np.log(p + 1e-9)) for p in posteriors]
    agree, precision, dacc = [], [], []
    for s, t in pairs():
        inv = np.empty(G, int)
        inv[dec[t]] = np.arange(G)
        neural, implied = C.hungarian(sim[s][t]), inv[dec[s]]
        same = neural == implied
        agree.append(same.mean())
        dacc.append((implied == np.arange(G)).mean())
        if same.any():
            precision.append((neural[same] == np.arange(G)[same]).mean())
    return float(np.mean(agree)), float(np.mean(precision)), float(np.mean(dacc))


def top1(posteriors):
    return float(np.mean([p.argmax(1) == np.arange(p.shape[0]) for p in posteriors]))


def stage_worlds():
    rng = np.random.default_rng(405)
    for mi, m in enumerate(B.MICE):
        c, fd, logits, z = FF.fold_inputs(mi, m, 1.5, True)
        for G in (340, 80, 40, 20, 10):
            acc, base_top, stats = [], [], []
            res = {(f, g): [] for f in (0.5, 1.0, 1.5) for g in GRID}
            for _ in range(1 if G == 340 else 12):
                idx = np.sort(rng.choice(340, G, replace=False))
                base = [c.posterior(x[np.ix_(idx, idx)], B.SHIPPED_TAU[mi]).astype(np.float64) for x in logits]
                sim = P.similarity(z[:, idx])
                acc.append(link_accuracy(sim))
                base_top.append(top1(base))
                stats.append(decoder_agreement(sim, base))
                for f in (0.5, 1.0, 1.5):
                    for lam, rounds in GRID:
                        res[f, (lam, rounds)].append(top1(P.pool(base, sim, min(acc[-1] * f, 0.95), rounds=rounds, lam=lam)))
            agree, precision, dacc = np.mean(stats, 0)
            B.log(f"f{B.FOLD} {m} G={G}: real link accuracy {np.mean(acc):.3f} | per-session top-1 {np.mean(base_top):.3f} | "
                  f"link-vs-decoder agreement {agree:.3f}, precision of agreed links {precision:.3f}, decoder link accuracy {dacc:.3f}")
            for f in (0.5, 1.0, 1.5):
                B.log(f"    stated = {f} x true: " + "  ".join(
                    f"lam {lam} r{rounds}: {np.mean(res[f, (lam, rounds)]):.3f} ({np.mean(res[f, (lam, rounds)]) - np.mean(base_top):+.3f})"
                    for lam, rounds in GRID))


def evidence(mi, m):
    c, fd, _ = B.shipped(B.FOLD)
    cnn = np.load(B.OUT / f"cnn_render_f{B.FOLD}_{m}.npy").astype(np.float64)
    ship = [fd["blocks"][mi * 4 + s][1].astype(np.float64) for s in range(4)]
    return c, ship, list(cnn), B.fold_data(m)[-1].astype(np.float64)


def stage_cross():
    rng = np.random.default_rng(406)
    truth = np.arange(340)
    for mi, m in enumerate(B.MICE):
        c, ship, cnn, z = evidence(mi, m)
        tau = B.SHIPPED_TAU[mi]
        post = dict(ship=[c.posterior(x, tau).astype(np.float64) for x in ship], cnn=[c.posterior(x, tau).astype(np.float64) for x in cnn])
        ids = {k: np.stack([p.argmax(1) for p in v]) for k, v in post.items()}
        B.log(f"f{B.FOLD} {m}: top-1 shipped {np.mean(ids['ship'] == truth):.3f} cnn {np.mean(ids['cnn'] == truth):.3f} | "
              f"shipped-vs-cnn agreement {np.mean(ids['ship'] == ids['cnn']):.3f}")
        real = P.similarity(z)
        worlds = [("real links", real, link_accuracy(real))]
        for level in (0.25, 0.5):
            worlds.append(("injected truth", *FF.sims_at(z, level, rng)))
        for name, link, acc in worlds:
            for stated in sorted({round(acc, 3), 0.1, 0.3}):
                for lam, rounds in GRID:
                    row = []
                    for a, b in (("ship", "cnn"), ("cnn", "ship")):
                        pid = np.stack([p.argmax(1) for p in P.pool(post[a], link, stated, rounds=rounds, lam=lam)])
                        row.append(f"{a} pooled: top-1 {np.mean(pid == truth) - np.mean(ids[a] == truth):+.3f}, "
                                   f"agreement with per-session {b} {np.mean(pid == ids[b]) - np.mean(ids[a] == ids[b]):+.3f}")
                    B.log(f"   {name} (true {acc:.2f}) stated {stated:.2f} lam {lam} r{rounds}: " + " | ".join(row))


def stage_profile():
    def sims(f):
        return [[None if s == t else P.unit(f[s]) @ P.unit(f[t]).T for t in range(4)] for s in range(4)]

    for mi, m in enumerate(B.MICE):
        c, ship, cnn, z = evidence(mi, m)
        fused = [B.fuse(ship[s], cnn[s], 1.5) for s in range(4)]
        post = [c.posterior(x, B.SHIPPED_TAU[mi]).astype(np.float64) for x in fused]
        cands = {f"{name} logits": sims([C.rowz(x) for x in ev]) for name, ev in (("shipped", ship), ("cnn", cnn), ("fused", fused))}
        cands["fused log-posterior"] = sims([np.log(p + 1e-6) for p in post])
        accs = {k: link_accuracy(v) for k, v in cands.items()}
        B.log(f"f{B.FOLD} {m}: per-session top-1 {top1(post):.3f} | raw-activity links {link_accuracy(P.similarity(z)):.3f} | profile links "
              + ", ".join(f"{k} {v:.3f}" for k, v in accs.items()))
        best = max(accs, key=accs.get)
        for stated in (0.5 * accs[best], accs[best]):
            B.log(f"   pooled through {best} links, stated {stated:.2f}: " + "  ".join(
                f"lam {lam} r{rounds}: {top1(P.pool(post, cands[best], stated, rounds=rounds, lam=lam)):.3f}" for lam, rounds in GRID))


if __name__ == "__main__":
    globals()[f"stage_{sys.argv[1]}"]()
