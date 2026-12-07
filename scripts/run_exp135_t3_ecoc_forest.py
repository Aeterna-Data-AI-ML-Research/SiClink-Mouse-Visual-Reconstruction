#!/usr/bin/env python3
"""EXP135 Soft Hierarchical Neural ECOC Forest — standalone full-bank T3 decoder.

Attacks GT-outside-exp70-top20 via pooled binary identity decisions over 2408 glyphs.
No fusion into exp70. Fixed τ=0.36 + exp40/exp43 MBR. No τ/γ sweeps.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
LOCAL = Path("/Users/mz/.cache/exp135_local")
sys.path.insert(0, "/Users/mz/.cache/exp129_torch_site")
sys.path.insert(0, str(ROOT))

import numpy as np

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp135_t3_ecoc_forest"
CACHE = ROOT / ".cache_tmp/exp135_t3_ecoc_forest"
Y9_PATH = LOCAL / "Y9_banks_f0.npz"
UTIL40 = LOCAL / "utility_f0.npy"
CORR43 = LOCAL / "correction_f0.npz"
POST70 = LOCAL / "t3_posteriors.npz"
PAIRS70 = LOCAL / "pairs_f0.npz"
EXP70_MEAN = 22.520
EXP70_M1 = 24.380
EXP70_M2 = 20.659
G = 2408
MICE = ("mice1", "mice2")
N_TREES = 8
PCA_DIM = 64
LEAF_MAX = 12
TAU = 0.36
TREE_SEEDS = (13501, 13502, 13503, 13504, 13505, 13506, 13507, 13508)


def log(msg: str) -> None:
    print(msg, flush=True)


# ───────────────────────── LDA / PCA / tree primitives ─────────────────────────
def lw_cov(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf cov, assume_centered=True. X (n,p)."""
    X = np.asarray(X, np.float64)
    n, p = X.shape
    assert n >= 2 and p >= 1
    emp = (X.T @ X) / n
    mu = float(np.trace(emp)) / p
    delta = float(np.sum((emp - mu * np.eye(p)) ** 2))
    x2 = np.sum(X * X, axis=1)
    term1 = float(np.sum(x2 ** 2))
    Sx = X @ emp
    term2 = float(2.0 * np.sum(X * Sx))
    term3 = float(n * np.sum(emp ** 2))
    beta = min((term1 - term2 + term3) / n, delta)
    alpha = 0.0 if delta < 1e-18 else float(np.clip(beta / delta / n, 0.0, 1.0))
    return (1.0 - alpha) * emp + alpha * mu * np.eye(p), alpha


def fit_pca(X: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train-only PCA. Returns mean (p,), components (dim,p), explained."""
    X = np.asarray(X, np.float64)
    mean = X.mean(0)
    Xc = X - mean
    # economy SVD on centered data
    n, p = Xc.shape
    dim = int(min(dim, n - 1, p))
    if n >= p:
        cov = (Xc.T @ Xc) / max(n - 1, 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1][:dim]
        comp = evecs[:, order].T  # (dim,p)
        ev = evals[order]
    else:
        # thin SVD
        u, s, vt = np.linalg.svd(Xc, full_matrices=False)
        comp = vt[:dim]
        ev = (s[:dim] ** 2) / max(n - 1, 1)
    return mean.astype(np.float64), comp.astype(np.float64), ev.astype(np.float64)


def apply_pca(X: np.ndarray, mean: np.ndarray, comp: np.ndarray) -> np.ndarray:
    return ((np.asarray(X, np.float64) - mean) @ comp.T).astype(np.float64)


@dataclass
class BinLDA:
    w: np.ndarray
    b: float
    alpha: float

    def log_probs(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Soft shared-cov Gaussian LDA → (log P(left), log P(right))."""
        delta = X @ self.w - self.b  # >0 → left
        # numerically stable log-sigmoid
        # P(L)=σ(δ), P(R)=σ(-δ)
        lp_l = np.empty(len(X), np.float64)
        lp_r = np.empty(len(X), np.float64)
        pos = delta >= 0
        # σ(δ)=1/(1+e^{-δ}); logσ(δ)= -softplus(-δ)
        # softplus(x)=log(1+e^x)
        d = delta
        # log σ(d) = -log(1+e^{-d}) ; for d>=0: -log1p(exp(-d)); for d<0: d - log1p(exp(d))
        lp_l[pos] = -np.log1p(np.exp(-d[pos]))
        lp_l[~pos] = d[~pos] - np.log1p(np.exp(d[~pos]))
        lp_r[pos] = -d[pos] - np.log1p(np.exp(-d[pos]))
        lp_r[~pos] = -np.log1p(np.exp(d[~pos]))
        return lp_l, lp_r


def fit_bin_lda(Xl: np.ndarray, Xr: np.ndarray) -> BinLDA:
    Xl = np.asarray(Xl, np.float64)
    Xr = np.asarray(Xr, np.float64)
    assert len(Xl) >= 2 and len(Xr) >= 2
    mu_l, mu_r = Xl.mean(0), Xr.mean(0)
    # center each class then pool
    Z = np.concatenate([Xl - mu_l, Xr - mu_r], 0)
    Sigma, alpha = lw_cov(Z)
    # ridge floor for invertibility
    Sigma = Sigma + 1e-6 * np.eye(Sigma.shape[0])
    w = np.linalg.solve(Sigma, mu_l - mu_r)
    b = 0.5 * float(w @ (mu_l + mu_r))
    return BinLDA(w=w.astype(np.float64), b=float(b), alpha=float(alpha))


def balanced_2means(C: np.ndarray, rng: np.random.Generator, n_iter: int = 12) -> np.ndarray:
    """Return boolean mask: True → left. |left| = n//2."""
    C = np.asarray(C, np.float64)
    n = len(C)
    assert n >= 2
    # init: two random distinct points
    pick = rng.choice(n, size=2, replace=False)
    c0, c1 = C[pick[0]].copy(), C[pick[1]].copy()
    lab = np.zeros(n, np.int8)
    for _ in range(n_iter):
        d0 = np.sum((C - c0) ** 2, 1)
        d1 = np.sum((C - c1) ** 2, 1)
        lab = (d1 < d0).astype(np.int8)  # 0→left(c0), 1→right(c1)
        if lab.min() == lab.max():
            # collapse — random half
            lab = np.zeros(n, np.int8)
            lab[rng.permutation(n)[: n // 2]] = 1
            break
        c0 = C[lab == 0].mean(0)
        c1 = C[lab == 1].mean(0)
    # balance to exact half by distance margin
    margin = np.sum((C - c1) ** 2, 1) - np.sum((C - c0) ** 2, 1)  # >0 prefers left
    order = np.argsort(-margin)  # strongest left first
    left = np.zeros(n, bool)
    left[order[: n // 2]] = True
    return left


@dataclass
class Node:
    glyphs: np.ndarray  # int indices 0..G-1
    lda: BinLDA | None = None
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.lda is None


def build_tree(
    glyphs: np.ndarray,
    centroids: np.ndarray,
    trials: np.ndarray,
    by_glyph: list[np.ndarray],
    rng: np.random.Generator,
    leaf_max: int = LEAF_MAX,
) -> Node:
    """Recursive balanced ECOC node. by_glyph[g] = row indices into trials."""
    glyphs = np.asarray(glyphs, np.int64)
    node = Node(glyphs=glyphs)
    if len(glyphs) <= leaf_max:
        return node
    C = centroids[glyphs]
    left_mask = balanced_2means(C, rng)
    if left_mask.sum() == 0 or left_mask.sum() == len(glyphs):
        return node
    g_left = glyphs[left_mask]
    g_right = glyphs[~left_mask]
    idx_l = np.concatenate([by_glyph[int(g)] for g in g_left]) if len(g_left) else np.zeros(0, np.int64)
    idx_r = np.concatenate([by_glyph[int(g)] for g in g_right]) if len(g_right) else np.zeros(0, np.int64)
    if len(idx_l) < 2 or len(idx_r) < 2:
        return node
    node.lda = fit_bin_lda(trials[idx_l], trials[idx_r])
    node.left = build_tree(g_left, centroids, trials, by_glyph, rng, leaf_max)
    node.right = build_tree(g_right, centroids, trials, by_glyph, rng, leaf_max)
    return node


def score_tree(root: Node, Q: np.ndarray, G: int = G) -> np.ndarray:
    """Soft path log-prob sum → (N, G)."""
    L = np.zeros((len(Q), G), np.float64)
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_leaf or node.lda is None or node.left is None or node.right is None:
            continue
        lp_l, lp_r = node.lda.log_probs(Q)
        L[:, node.left.glyphs] += lp_l[:, None]
        L[:, node.right.glyphs] += lp_r[:, None]
        stack.append(node.left)
        stack.append(node.right)
    return L


def flatten_y9(raw: np.ndarray, sw: np.ndarray) -> np.ndarray:
    """(G,4,U,9) × sqrt_w → (G,4,D)."""
    G_, R, U, T = raw.shape
    sw = sw.reshape(U, T)
    return (raw * sw[None, None]).reshape(G_, R, U * T).astype(np.float32)


# ───────────────────────── forest fit / score ─────────────────────────
@dataclass
class ForestPack:
    mean: np.ndarray
    comp: np.ndarray
    centroids: np.ndarray  # (G,d) in PCA space
    trees: list
    train_reps: list


def fit_forest(
    banks: list[np.ndarray],
    train_reps: list[int],
    target_sess: int,
    seeds: tuple[int, ...] = TREE_SEEDS,
) -> ForestPack:
    """banks: list of 3 sessions, each (G,4,D). Centroid = 0.5*day + 0.5*shared.

    PCA + LDA trials pooled across sessions × train_reps. NegCtrl is column-shuffle of L.
    """
    assert len(banks) == 3 and target_sess in (0, 1, 2)
    day_means = [b[:, train_reps].mean(1) for b in banks]  # each (G,D)
    shared = np.mean(np.stack(day_means, 0), 0)
    cent_raw = 0.5 * day_means[target_sess] + 0.5 * shared  # (G,D)

    feats, labels = [], []
    for b in banks:
        for r in train_reps:
            feats.append(np.asarray(b[:, r], np.float64))
            labels.append(np.arange(G, dtype=np.int64))
    X_all = np.concatenate(feats, 0)  # (3*|reps|*G, D)
    y_all = np.concatenate(labels, 0)

    mean, comp, _ = fit_pca(X_all, PCA_DIM)
    Z_all = apply_pca(X_all, mean, comp)
    Z_cent = apply_pca(cent_raw, mean, comp)
    by_glyph: list[np.ndarray] = [np.zeros(0, np.int64) for _ in range(G)]
    order = np.argsort(y_all, kind="mergesort")
    y_s, z_idx = y_all[order], order
    cuts = np.flatnonzero(np.r_[True, y_s[1:] != y_s[:-1], True])
    for a, b in zip(cuts[:-1], cuts[1:]):
        by_glyph[int(y_s[a])] = z_idx[a:b].astype(np.int64)
    trees = []
    for seed in seeds:
        rng = np.random.default_rng(seed + 17 * target_sess + 101 * len(train_reps))
        root = build_tree(np.arange(G, dtype=np.int64), Z_cent, Z_all, by_glyph, rng, LEAF_MAX)
        trees.append(root)
    return ForestPack(mean=mean, comp=comp, centroids=Z_cent, trees=trees, train_reps=list(train_reps))


def score_forest(pack: ForestPack, Q: np.ndarray) -> np.ndarray:
    """Q (G,D) → L (G,G) summed soft log-probs across trees."""
    Z = apply_pca(Q, pack.mean, pack.comp)
    L = np.zeros((len(Q), G), np.float64)
    for t in pack.trees:
        L += score_tree(t, Z, G)
    return L.astype(np.float32)


def ranks_of_truth(L: np.ndarray, truth: np.ndarray | None = None) -> np.ndarray:
    """0-based rank of true class (diagonal if truth is None)."""
    n = len(L)
    if truth is None:
        truth = np.arange(n) % G
    # rank = number of scores strictly greater than truth score
    ts = L[np.arange(n), truth]
    return (L > ts[:, None]).sum(1).astype(np.int32)


def recall_at(ranks: np.ndarray, k: int) -> float:
    return float((ranks < k).mean())


# ───────────────────────── main ─────────────────────────
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    from scripts.exp32_expected_ocf import posterior
    from scripts.exp40_portable import corrected_utility
    from siclink.exp121_core.common import fold_ctx, make_memo, exact_png
    from siclink.paired_gate import paired_sample_bootstrap_z

    log("=" * 72)
    log("EXP135 Soft Hierarchical Neural ECOC Forest")
    log("  8 trees × balanced 2-means × auto-shrink LDA; soft path scores")
    log("  standalone τ=0.36 + exp40/43 MBR; NO exp70 fusion; NO τ sweep")
    log("=" * 72)

    ctx = fold_ctx(0)
    ids = np.asarray(ctx["ids"], np.int64)
    pix = ctx["pix"]
    assert len(ids) == G

    u = np.load(UTIL40)
    with np.load(CORR43) as z:
        util = corrected_utility(np.asarray(u), dict(z)).astype(np.float64)

    zy9 = np.load(Y9_PATH)
    with np.load(POST70) as z:
        P70 = {m: np.asarray(z[f"P_{m}"], np.float32) for m in MICE}
    # exp70 ranks
    truth_local = np.tile(np.arange(G), 3)  # within-fold glyph index 0..G-1 per block
    r70 = {}
    for m in MICE:
        r70[m] = ranks_of_truth(P70[m], truth_local)
        log(f"exp70 {m} R@20={recall_at(r70[m],20):.4f} R@100={recall_at(r70[m],100):.4f}")

    memo = make_memo("exp135_t3_f0", [PAIRS70])
    memo.path = OUT / "pairs_f0.npz"
    truth_global = np.tile(ids, 3)

    report_mice = {}

    for mouse in MICE:
        log(f"\n===== {mouse} =====")
        sw = np.asarray(zy9[f"{mouse}_sqrt_w"], np.float64)
        banks = [flatten_y9(np.asarray(zy9[f"{mouse}_s{s}"], np.float32), sw) for s in range(3)]
        # banks[s]: (G,4,D)

        # ── Outer: train reps {0,1,2}, query rep 3 ──
        pred_blocks = []
        L_blocks = []
        util_sess = []
        for j in range(3):
            log(f"  fit forest sess{j} train_reps={{0,1,2}} …")
            pack = fit_forest(banks, train_reps=[0, 1, 2], target_sess=j)
            Q = banks[j][:, 3]  # (G,D) outer query
            L = score_forest(pack, Q)
            L_blocks.append(L)
            post = posterior(L, TAU)
            pred = (post @ util.T).argmax(1)
            pred_blocks.append(pred)
            util_sess.append(float(util[np.arange(G), pred].mean()))
            log(f"  sess{j}: util={util_sess[-1]:.3f} top1={float((pred==np.arange(G)).mean()):.4f}")

        L_all = np.concatenate(L_blocks, 0)  # (3G,G)
        pred_ids = ids[np.concatenate(pred_blocks)]
        ranks = ranks_of_truth(L_all, truth_local)
        r20 = recall_at(ranks, 20)
        r100 = recall_at(ranks, 100)
        sc = exact_png(pred_ids, truth_global, pix, memo)
        log(f"{mouse} Exact={sc.mean():.4f} R@20={r20:.4f} R@100={r100:.4f}")

        # recovery vs exp70
        outside70 = r70[mouse] >= 20
        recover = outside70 & (ranks < 20)
        recover_frac = float(recover.mean())  # of ALL rows
        recover_among = float(recover[outside70].mean()) if outside70.any() else 0.0
        log(f"{mouse} recover_all={recover_frac:.4f} recover_among_out70={recover_among:.4f} out70_rate={outside70.mean():.4f}")

        # NegCtrl: shuffle score columns
        rng_neg = np.random.default_rng(1350 + hash(mouse) % 1000)
        perm = rng_neg.permutation(G)
        L_neg = L_all[:, perm]
        ranks_neg = ranks_of_truth(L_neg, truth_local)
        post_neg = posterior(L_neg[:G], TAU)  # one block enough for util bound; do all
        pred_neg_blocks = []
        for b in range(3):
            pn = posterior(L_neg[b * G : (b + 1) * G], TAU)
            pred_neg_blocks.append((pn @ util.T).argmax(1))
        pred_neg_ids = ids[np.concatenate(pred_neg_blocks)]
        sc_neg = exact_png(pred_neg_ids, truth_global, pix, memo)
        r20_neg = recall_at(ranks_neg, 20)
        log(f"{mouse} NegCtrl R@20={r20_neg:.4f} Exact={sc_neg.mean():.4f}")
        assert r20_neg <= 0.012 + 1e-6 or sc_neg.mean() <= 14.5, (r20_neg, sc_neg.mean())

        arch = np.load(LOCAL / f"f0_{mouse}.npz")
        sc_arch = np.asarray(arch["score"], np.float64)

        report_mice[mouse] = dict(
            exact=float(sc.mean()),
            exact_arch70=float(sc_arch.mean()),
            delta_vs_arch70=float(sc.mean() - sc_arch.mean()),
            util_mean=float(np.mean(util_sess)),
            util_sess=util_sess,
            r20=r20,
            r100=r100,
            r20_exp70=float(recall_at(r70[mouse], 20)),
            r100_exp70=float(recall_at(r70[mouse], 100)),
            recover_frac_all=recover_frac,
            recover_among_out70=recover_among,
            out70_rate=float(outside70.mean()),
            neg_r20=r20_neg,
            neg_exact=float(sc_neg.mean()),
            scores=sc,
            scores_arch=sc_arch,
            ranks=ranks,
        )
        np.savez_compressed(
            CACHE / f"{mouse}.npz",
            score=sc,
            arch=sc_arch,
            ranks=ranks,
            r70=r70[mouse],
            pred=pred_ids,
            L_block0=L_blocks[0],  # keep one for audit
        )

    memo.save()

    mean_exact = 0.5 * (report_mice["mice1"]["exact"] + report_mice["mice2"]["exact"])
    mean_r20 = 0.5 * (report_mice["mice1"]["r20"] + report_mice["mice2"]["r20"])
    mean_r100 = 0.5 * (report_mice["mice1"]["r100"] + report_mice["mice2"]["r100"])
    mean_recover = 0.5 * (
        report_mice["mice1"]["recover_frac_all"] + report_mice["mice2"]["recover_frac_all"]
    )
    mean_arch = 0.5 * (report_mice["mice1"]["exact_arch70"] + report_mice["mice2"]["exact_arch70"])
    d_m1 = report_mice["mice1"]["delta_vs_arch70"]
    d_m2 = report_mice["mice2"]["delta_vs_arch70"]

    a = np.concatenate([report_mice[m]["scores"] for m in MICE])
    b = np.concatenate([report_mice[m]["scores_arch"] for m in MICE])
    boot = paired_sample_bootstrap_z(
        a.reshape(-1, G).mean(0), b.reshape(-1, G).mean(0), seed=135
    )
    delta, z = float(a.mean() - b.mean()), float(boot["z"])

    # Gates from Codex
    gate_r20 = mean_r20 >= 0.30
    gate_r100 = mean_r100 >= 0.55
    gate_recover = mean_recover >= 0.05
    gate_exact = mean_exact >= 23.520 and delta >= 1.0 and z >= 3.0
    gate_floors = report_mice["mice1"]["exact"] >= EXP70_M1 and report_mice["mice2"]["exact"] >= EXP70_M2
    gate_neg = all(report_mice[m]["neg_r20"] <= 0.012 and report_mice[m]["neg_exact"] <= 14.5 for m in MICE)

    if gate_r20 and gate_r100 and gate_recover and gate_exact and gate_floors and gate_neg:
        verdict = "LEAP_KEEP"
    elif delta >= 0.50 and z >= 3 and d_m1 > 0 and d_m2 > 0 and gate_r20:
        verdict = "SOLID_KEEP"
    elif mean_r20 >= report_mice["mice1"]["r20_exp70"] and mean_recover >= 0.02 and delta > 0:
        verdict = "SIGNAL_ITERATE"
    else:
        verdict = "KILL"

    wall = time.time() - t0
    rep = dict(
        experiment="EXP135_T3_ECOC_FOREST",
        compliance_tag="TRANSDUCTIVE",
        ALLOW_KAGGLE_SUBMIT=False,
        prior_kills=["EXP133 matcher fusion", "EXP134 10U LDA fusion"],
        protocol=dict(
            n_trees=N_TREES,
            pca_dim=PCA_DIM,
            leaf_max=LEAF_MAX,
            tau=TAU,
            train_reps=[0, 1, 2],
            query_rep=3,
            centroid="0.5*same_day+0.5*shared",
            fusion="NONE_standalone",
        ),
        mean_exact=mean_exact,
        mean_arch70=mean_arch,
        mean_r20=mean_r20,
        mean_r100=mean_r100,
        mean_recover_all=mean_recover,
        delta_vs_arch70=delta,
        z=z,
        d_m1=d_m1,
        d_m2=d_m2,
        gates=dict(
            r20=gate_r20,
            r100=gate_r100,
            recover=gate_recover,
            exact=gate_exact,
            floors=gate_floors,
            neg=gate_neg,
        ),
        mice={
            m: {k: v for k, v in report_mice[m].items() if k not in ("scores", "scores_arch", "ranks")}
            for m in MICE
        },
        verdict=verdict,
        wall_s=wall,
    )
    (OUT / "REPORT_exp135.json").write_text(json.dumps(rep, indent=2, default=float))

    print("\n## EXP135 Soft Hierarchical Neural ECOC Forest")
    print("| mouse | Exact | vs70 | R@20 | R@100 | recover_all | Neg R@20 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in MICE:
        r = report_mice[m]
        print(
            f"| {m} | {r['exact']:.3f} | {r['delta_vs_arch70']:+.3f} | {r['r20']:.3f} | "
            f"{r['r100']:.3f} | {r['recover_frac_all']:.3f} | {r['neg_r20']:.4f} |"
        )
    print(
        f"| mean | {mean_exact:.3f} | {delta:+.3f} | {mean_r20:.3f} | {mean_r100:.3f} | "
        f"{mean_recover:.3f} | — |"
    )
    print(
        f"**VERDICT={verdict}** z={z:.2f} gates={rep['gates']} wall_s={wall:.1f} "
        f"ALLOW_KAGGLE_SUBMIT=False"
    )
    print(f"wrote {OUT / 'REPORT_exp135.json'}")


if __name__ == "__main__":
    main()
