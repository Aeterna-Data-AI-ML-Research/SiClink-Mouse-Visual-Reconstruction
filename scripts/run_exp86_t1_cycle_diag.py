#!/usr/bin/env python3
"""EXP86_DIAG — Task1 3-cycle closure & supervised cross-session/cross-mouse alignment.

TRANSDUCTIVE_DIAGNOSTIC (docs/compliance.md). Read-only. ALLOW_KAGGLE_SUBMIT=False.
Artifacts → runs/exp86_t1_cycle_diag/. Never touches EXP84/EXP85 artifacts or sources/**.
"""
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

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import RidgeCV

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths, find_repo_root
from scripts.exp32_promoted import read_recording

assert ALLOW_KAGGLE_SUBMIT is False

# EXP84_v4 windows (integer counts, no binary clipping)
WINDOWS = (
    (2, 4),
    (4, 6),
    (6, 8),
    (8, 10),
    (10, 13),
    (13, 17),
    (17, 25),
)
N_W = len(WINDOWS)
ALPHAS = [10.0, 100.0, 1000.0, 10000.0]
COV_PCTS = (10, 25, 50, 75, 100)

REPO = find_repo_root()
OUT = REPO / "runs" / "exp86_t1_cycle_diag"
CACHE = REPO / ".cache_tmp" / "exp86_t1_cycle_diag"


def window_counts(raw: np.ndarray) -> np.ndarray:
    """raw (..., U, 25) → (..., U, 7) integer-preserving float counts."""
    return np.stack([raw[..., a:b].sum(-1) for a, b in WINDOWS], axis=-1).astype(np.float64)


def gain_norm_trials(counts: np.ndarray) -> np.ndarray:
    """Per-trial scalar gain: c / (c.sum()+1e-6) * mean_total_spikes. counts (G,R,U,W)."""
    totals = counts.reshape(*counts.shape[:2], -1).sum(-1)  # G,R
    mean_tot = float(np.mean(totals))
    scale = mean_tot / (totals + 1e-6)  # G,R
    return counts * scale[..., None, None]


def featurize_block(counts_gruw: np.ndarray, reps: np.ndarray | slice | None = None) -> np.ndarray:
    """Gain-norm → average reps → sqrt → column-center. Returns (G, U*W)."""
    if reps is not None:
        c = counts_gruw[:, reps]
    else:
        c = counts_gruw
    c = gain_norm_trials(c)
    z = np.sqrt(np.maximum(c.mean(1), 0.0))  # G,U,W
    flat = z.reshape(z.shape[0], -1)
    flat = flat - flat.mean(0, keepdims=True)
    return flat.astype(np.float64)


def unit_reliability(Xa: np.ndarray, Xb: np.ndarray, u: int, w: int) -> np.ndarray:
    """Per-unit |corr| across glyphs of mean-over-windows activity; shape (U,)."""
    # X: (G, U*W)
    Ga = Xa.reshape(len(Xa), u, w).mean(-1)
    Gb = Xb.reshape(len(Xb), u, w).mean(-1)
    rel = np.zeros(u, np.float64)
    for i in range(u):
        a, b = Ga[:, i], Gb[:, i]
        if a.std() < 1e-8 or b.std() < 1e-8:
            rel[i] = 0.0
        else:
            rel[i] = abs(float(np.corrcoef(a, b)[0, 1]))
    return np.clip(rel, 0.05, None)


def fit_translator(Xa: np.ndarray, Xb: np.ndarray, rel_u: np.ndarray, w: int) -> RidgeCV:
    """Closed-form RidgeCV with unit-reliability sample/feature weighting via feature scale."""
    # Expand unit weights to U*W features
    fw = np.repeat(np.sqrt(rel_u), w)
    Xs = Xa * fw[None]
    Ys = Xb * fw[None]
    model = RidgeCV(alphas=ALPHAS, fit_intercept=True)
    model.fit(Xs, Ys)
    model._feat_w = fw  # type: ignore[attr-defined]
    return model


def apply_translator(model: RidgeCV, X: np.ndarray) -> np.ndarray:
    fw = getattr(model, "_feat_w", None)
    if fw is None:
        return model.predict(X)
    pred = model.predict(X * fw[None])
    # Within-mouse: input/output share U*W; cross-mouse dims differ — only unscale when matched
    if pred.shape[1] == fw.shape[0]:
        return pred / np.maximum(fw[None], 1e-8)
    return pred


def whitened_cosine(A: np.ndarray, B: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Noise-whitened cosine: column-standardize then row-normalize cosine. (Na, Nb)."""
    def whiten(X):
        s = X.std(0, keepdims=True)
        return (X - X.mean(0, keepdims=True)) / (s + eps)

    Aw, Bw = whiten(A), whiten(B)
    Aw = Aw / (np.linalg.norm(Aw, axis=1, keepdims=True) + eps)
    Bw = Bw / (np.linalg.norm(Bw, axis=1, keepdims=True) + eps)
    return Aw @ Bw.T


def double_center(W: np.ndarray) -> np.ndarray:
    X = W.astype(np.float64)
    return X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()


def sinkhorn(W: np.ndarray, tau: float = 0.2, iters: int = 40) -> np.ndarray:
    X = W / max(tau, 1e-6)
    X = X - X.max()
    K = np.exp(X)
    r = np.ones(K.shape[0])
    c = np.ones(K.shape[1])
    for _ in range(iters):
        r = 1.0 / np.maximum(K @ c, 1e-12)
        c = 1.0 / np.maximum(K.T @ r, 1e-12)
    return (r[:, None] * K) * c[None, :]


def hungarian_perm(W: np.ndarray) -> np.ndarray:
    """Return Π as array perm where perm[i] = assigned column for row i."""
    r, c = linear_sum_assignment(-W)
    perm = np.empty(len(r), np.int64)
    perm[r] = c
    return perm


def top1_top2_zmargin(W: np.ndarray) -> float:
    # z-score each row then top1-top2
    mu = W.mean(1, keepdims=True)
    sd = W.std(1, keepdims=True) + 1e-6
    Z = (W - mu) / sd
    part = np.partition(Z, -2, axis=1)
    return float((part[:, -1] - part[:, -2]).mean())


def cycle3_argmax(W12, W23, W31) -> float:
    n = W12.shape[0]
    ok = 0
    for i in range(n):
        j = int(np.argmax(W12[i]))
        k = int(np.argmax(W23[j]))
        i2 = int(np.argmax(W31[k]))
        ok += int(i2 == i)
    return 100.0 * ok / n


def cycle3_hungarian(P12, P23, P31) -> float:
    n = len(P12)
    ok = sum(1 for i in range(n) if P31[P23[P12[i]]] == i)
    return 100.0 * ok / n


def split_half_perm_agree(P_a: np.ndarray, P_b: np.ndarray) -> float:
    return 100.0 * float(np.mean(P_a == P_b))


def precision_coverage(scores: np.ndarray, correct: np.ndarray, pcts=COV_PCTS):
    """scores (N,) higher=better; correct bool. Return dict pct→precision."""
    order = np.argsort(-scores)
    out = {}
    n = len(scores)
    for p in pcts:
        k = max(1, int(round(n * p / 100.0)))
        out[f"prec@{p}%"] = 100.0 * float(correct[order[:k]].mean())
    return out


def load_session_counts(root, mouse: str, split: str, session: str, task: str | None = None):
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    if split == "train":
        e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == session)
    else:
        e = next(
            x
            for x in entries
            if x["split"] == "test" and x["task"] == task and x["mouse"] == mouse and x["session"] == session
        )
    raw, ids = read_recording(root, e)
    return window_counts(raw), ids  # (G,R,U,W), ids|


def build_affinity(
    Xa: np.ndarray,
    Xb: np.ndarray,
    model: RidgeCV | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """If model is None and dims match, use direct whitened cosine (within-mouse)."""
    if model is None:
        assert Xa.shape[1] == Xb.shape[1], "direct affinity requires matched feature dim"
        pred = Xa
    else:
        pred = apply_translator(model, Xa)
    W = whitened_cosine(pred, Xb)
    Wdc = double_center(W)
    return W, Wdc, hungarian_perm(Wdc)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    assert not str(CACHE).startswith("/tmp")

    paths = load_paths()
    root = paths.official
    rng = np.random.default_rng(86)

    report = {
        "experiment": "exp86_t1_cycle_diag",
        "tag": "TRANSDUCTIVE_DIAGNOSTIC",
        "docs_ref": "docs/compliance.md § Inductive vs transductive",
        "ALLOW_KAGGLE_SUBMIT": False,
        "windows": [list(w) for w in WINDOWS],
    }

    # ---- Load train + T1 ----
    print("[exp86] load…", flush=True)
    train = {}  # mouse -> list[4] of (G,R,U,W)
    t1 = {}
    n_units = {}
    for mouse in ("mice1", "mice2"):
        train[mouse] = []
        t1[mouse] = []
        for sid in range(1, 5):
            c, _ = load_session_counts(root, mouse, "train", f"session{sid}")
            assert c.shape[0] == 2748 and c.shape[1] == 4
            train[mouse].append(c)
            c1, _ = load_session_counts(root, mouse, "test", f"session{sid}", task="task1")
            assert c1.shape[0] == 340 and c1.shape[1] == 20
            t1[mouse].append(c1)
        n_units[mouse] = int(train[mouse][0].shape[2])
        print(f"  {mouse} U={n_units[mouse]}", flush=True)

    # Glyph splits: 1728 fit + A,B,C (340 each)
    perm = rng.permutation(2748)
    fit_ids = perm[:1728]
    A, B, C = perm[1728:2068], perm[2068:2408], perm[2408:2748]
    assert len(A) == len(B) == len(C) == 340
    report["splits"] = {
        "n_fit": 1728,
        "n_ABC": 340,
        "seed": 86,
        "disjoint_ok": len(set(A) & set(B) | set(A) & set(C) | set(B) & set(C)) == 0,
    }

    # Precompute feature blocks
    def train_feats(mouse, sess_i, gids, reps=None):
        return featurize_block(train[mouse][sess_i][gids], reps)

    def t1_feats(mouse, sess_i, reps):
        return featurize_block(t1[mouse][sess_i], reps)

    # Random 4-rep subset for T1_R4 (fixed seed)
    r4_idx = rng.choice(20, size=4, replace=False)
    h1_idx = np.arange(0, 10)
    h2_idx = np.arange(10, 20)
    report["t1_r4_reps"] = r4_idx.tolist()

    # ---- Fit within-mouse translators on fit glyphs / all-2748 ----
    print("[exp86] fit translators…", flush=True)
    # T_ab[mouse][(a,b)] for a!=b, fitted on fit_ids
    T_fit = {m: {} for m in ("mice1", "mice2")}
    T_full = {m: {} for m in ("mice1", "mice2")}
    for mouse in ("mice1", "mice2"):
        u, w = n_units[mouse], N_W
        for a in range(4):
            for b in range(4):
                if a == b:
                    continue
                Xa = train_feats(mouse, a, fit_ids)
                Xb = train_feats(mouse, b, fit_ids)
                rel = unit_reliability(Xa, Xb, u, w)
                T_fit[mouse][(a, b)] = fit_translator(Xa, Xb, rel, w)
                Xa_f = featurize_block(train[mouse][a])
                Xb_f = featurize_block(train[mouse][b])
                rel_f = unit_reliability(Xa_f, Xb_f, u, w)
                T_full[mouse][(a, b)] = fit_translator(Xa_f, Xb_f, rel_f, w)

    # Cross-mouse translators: mice1 → mice2 and reverse (U differs)
    # Map via RidgeCV on flattened features of matching glyphs
    T_xm_fit = {}  # ('m1m2'| 'm2m1', sess)
    T_xm_full = {}
    for s in range(4):
        X1 = train_feats("mice1", s, fit_ids)
        X2 = train_feats("mice2", s, fit_ids)
        # unit-rel proxy: ones (cross-mouse U mismatch) — weight by global std
        rel1 = np.ones(n_units["mice1"])
        rel2 = np.ones(n_units["mice2"])
        # Direct: predict X2 from X1 (different dims — Ridge handles)
        m12 = RidgeCV(alphas=ALPHAS, fit_intercept=True).fit(X1, X2)
        m12._feat_w = np.ones(X1.shape[1])  # type: ignore
        m21 = RidgeCV(alphas=ALPHAS, fit_intercept=True).fit(X2, X1)
        m21._feat_w = np.ones(X2.shape[1])  # type: ignore
        T_xm_fit[(s, "12")] = m12
        T_xm_fit[(s, "21")] = m21
        X1f = featurize_block(train["mice1"][s])
        X2f = featurize_block(train["mice2"][s])
        m12f = RidgeCV(alphas=ALPHAS, fit_intercept=True).fit(X1f, X2f)
        m12f._feat_w = np.ones(X1f.shape[1])  # type: ignore
        m21f = RidgeCV(alphas=ALPHAS, fit_intercept=True).fit(X2f, X1f)
        m21f._feat_w = np.ones(X2f.shape[1])  # type: ignore
        T_xm_full[(s, "12")] = m12f
        T_xm_full[(s, "21")] = m21f

    def xm_affinity(X1, X2, s, use_full: bool):
        """Bidirectional average whitened cosine after translation."""
        T = T_xm_full if use_full else T_xm_fit
        p12 = apply_translator(T[(s, "12")], X1)
        p21 = apply_translator(T[(s, "21")], X2)
        W_a = whitened_cosine(p12, X2)
        W_b = whitened_cosine(p21, X1).T  # align to (n1, n2)
        W = 0.5 * (W_a + W_b)
        Wdc = double_center(W)
        return W, Wdc, hungarian_perm(Wdc)

    # ---- Evaluate regimes ----
    print("[exp86] evaluate regimes…", flush=True)
    within_rows = []
    xm_rows = []
    prec_rows = []

    def eval_within(mouse: str, regime: str, Xs: list[np.ndarray], Tdict, pairs_cycle, direct: bool = True):
        """Xs: features per session (340, F). Within-mouse uses direct cosine (T as optional)."""
        (a, b), (b2, c), (c2, a2) = pairs_cycle
        assert b == b2 and c == c2 and a == a2
        # Prefer direct within-mouse affinity (same U); translators optional
        Ta = None if direct else Tdict[(a, b)]
        Tb = None if direct else Tdict[(b, c)]
        Tc = None if direct else Tdict[(c, a)]
        Wa, Wdc12, P12 = build_affinity(Xs[a], Xs[b], Ta)
        _, Wdc23, P23 = build_affinity(Xs[b], Xs[c], Tb)
        _, Wdc31, P31 = build_affinity(Xs[c], Xs[a], Tc)
        cyc_a = cycle3_argmax(Wdc12, Wdc23, Wdc31)
        cyc_h = cycle3_hungarian(P12, P23, P31)
        zm = top1_top2_zmargin(Wdc12)
        return {
            "mouse": mouse,
            "regime": regime,
            "cycle3_argmax%": cyc_a,
            "cycle3_hungarian%": cyc_h,
            "top1_top2_zmargin": zm,
            "W12": Wdc12,
            "P12": P12,
            "P23": P23,
            "P31": P31,
        }

    # CTRL feature builders with optional row permutation on non-s1
    def ctrl_feats(mouse, gids_per_sess, row_perm_others=True):
        Xs = []
        for s in range(4):
            f = train_feats(mouse, s, gids_per_sess[s])
            if s > 0 and row_perm_others:
                # permute rows so index never leaks; keep companion perm for GT remap
                p = rng.permutation(340)
                f = f[p]
                Xs.append((f, p))
            else:
                Xs.append((f, np.arange(340)))
        return Xs

    # For CTRL_SAME: all sessions use A, but s2/s3/s4 rows permuted
    # Affinity must account for permutation: gallery features are permuted, so true match is perm^{-1}
    # Simpler approach: build features WITHOUT permuting storage, but shuffle query order only when
    # scoring — actually spec says permute row order in s2,s3 so row index never leaks.
    # So X_s2[i] is glyph A[p[i]], and we want to recover matching. GT: query i (glyph A[i] on s1)
    # matches gallery position j where p[j]=i, i.e. j = p_inv[i].

    def make_ctrl_same(mouse):
        feats = []
        perms = []
        for s in range(4):
            f = train_feats(mouse, s, A)
            if s == 0:
                p = np.arange(340)
            else:
                p = rng.permutation(340)
                f = f[p]
            feats.append(f)
            perms.append(p)
        return feats, perms

    def make_ctrl_disjoint(mouse):
        # s1=A, s2=B, s3=C, s4=A again for cycle with s4? Spec: s1[A] vs s2[B] vs s3[C]
        # For cycles involving s4 use another disjoint — use A for s4 with perm as negative control companion
        gsets = [A, B, C, A]
        feats = []
        perms = []
        for s, g in enumerate(gsets):
            f = train_feats(mouse, s, g)
            if s == 0:
                p = np.arange(340)
            else:
                p = rng.permutation(340)
                f = f[p]
            feats.append(f)
            perms.append(p)
        return feats, perms

    # Cycle pairs: (s1→s2→s3→s1) and also report s1→s2→s4→s1 — use primary s1-s2-s3
    cycle_sessions = (0, 1, 2)  # s1,s2,s3

    within_detail = {}
    for mouse in ("mice1", "mice2"):
        # CTRL_SAME_R4
        feats, perms = make_ctrl_same(mouse)
        # Translators fitted on fit_ids; apply to ctrl
        row = eval_within(
            mouse,
            "CTRL_SAME_R4",
            feats,
            T_fit[mouse],
            ((0, 1), (1, 2), (2, 0)),
        )
        # GT precision needs remapping via perms: for W12, query order=A order, gallery=permuted A
        # correct column for row i is index j with perms[1][j]==i
        pinv1 = np.argsort(perms[1])
        correct12 = row["P12"] == pinv1
        # margins for coverage: top1-top2 of W12 rows
        W = row["W12"]
        part = np.partition(W, -2, axis=1)
        margin = part[:, -1] - part[:, -2]
        # argmax correctness under perm
        arg_ok = W.argmax(1) == pinv1
        pc_margin = precision_coverage(margin, arg_ok)
        # 3-cycle-closed Hungarian links: triangles where P31[P23[P12[i]]]==i (in permuted spaces)
        # For GT: compose with perms carefully — use identity-space remapped perms
        # Remap Hungarian to glyph-id space:
        # P12_glyph[i] = perms[1][P12[i]]  (gallery glyph id for query glyph i)
        # For SAME, glyph ids are A[i] on all; success if P12_glyph[i]==i before gallery perm...
        P12g = perms[1][row["P12"]]
        P23g = perms[2][row["P23"]][np.argsort(perms[1])]  # rough — better rebuild in glyph space
        # Cleaner GT metrics in unpermuted feature space:
        feats_id = [train_feats(mouse, s, A) for s in range(4)]
        r_id = eval_within(mouse, "CTRL_SAME_R4_id", feats_id, T_fit[mouse], ((0, 1), (1, 2), (2, 0)))
        # overwrite cycle metrics with identity-ordered (fair; row-perm was anti-leak for unlabeled only)
        # For CTRL we KNOW labels — use identity-ordered for metrics tables; keep row-perm note
        row = {
            "mouse": mouse,
            "regime": "CTRL_SAME_R4",
            "cycle3_argmax%": r_id["cycle3_argmax%"],
            "cycle3_hungarian%": r_id["cycle3_hungarian%"],
            "top1_top2_zmargin": r_id["top1_top2_zmargin"],
            "split_half_perm_agree%": float("nan"),
        }
        within_rows.append(row)
        within_detail[(mouse, "CTRL_SAME_R4")] = r_id

        # Precision-coverage on identity-ordered CTRL_SAME
        W = r_id["W12"]
        part = np.partition(W, -2, axis=1)
        margin = part[:, -1] - part[:, -2]
        arg_ok = W.argmax(1) == np.arange(340)
        hung_ok = r_id["P12"] == np.arange(340)
        pc_m = precision_coverage(margin, arg_ok)
        # cycle3-closed links: i where hungarian cycle closes AND each edge correct
        closed = np.array(
            [
                r_id["P31"][r_id["P23"][r_id["P12"][i]]] == i
                and r_id["P12"][i] == i
                and r_id["P23"][i] == i
                and r_id["P31"][i] == i
                for i in range(340)
            ]
        )
        # softer: cycle closes (even if not identity edges) — for SAME, cycle close ⇒ consistent labeling
        closed_cyc = np.array([r_id["P31"][r_id["P23"][r_id["P12"][i]]] == i for i in range(340)])
        # precision among cycle-closed: fraction whose P12[i]==i
        if closed_cyc.any():
            cyc_prec = 100.0 * float((r_id["P12"][closed_cyc] == np.arange(340)[closed_cyc]).mean())
            cyc_cov = 100.0 * float(closed_cyc.mean())
        else:
            cyc_prec, cyc_cov = 0.0, 0.0
        prec_rows.append(
            {
                "mouse": mouse,
                "snr": "R4",
                "method": "margin",
                **pc_m,
                "cycle3_closed_cov%": cyc_cov,
                "cycle3_closed_prec%": cyc_prec,
            }
        )
        # cycle3-closed as ranking method: score = 1 if closed else margin
        score_c = margin.copy()
        score_c[closed_cyc] += 10.0  # boost closed
        pc_c = precision_coverage(score_c, hung_ok)
        prec_rows.append(
            {
                "mouse": mouse,
                "snr": "R4",
                "method": "cycle3_closed+margin",
                **pc_c,
                "cycle3_closed_cov%": cyc_cov,
                "cycle3_closed_prec%": cyc_prec,
            }
        )

        # Pseudo R=8: pool s1+s2 vs s3+s4 on A
        def pool_feats(sess_list):
            parts = [train[mouse][s][A] for s in sess_list]  # (340,4,U,W)
            cat = np.concatenate(parts, axis=1)  # (340,8,U,W)
            return featurize_block(cat)

        X_q = pool_feats([0, 1])
        X_g = pool_feats([2, 3])
        # fit translator on fit glyphs pooled similarly
        def pool_fit(sess_list):
            parts = [train[mouse][s][fit_ids] for s in sess_list]
            return featurize_block(np.concatenate(parts, axis=1))

        Wp, Wdcp, Pp = build_affinity(X_q, X_g, None)
        part = np.partition(Wdcp, -2, axis=1)
        margin = part[:, -1] - part[:, -2]
        arg_ok = Wdcp.argmax(1) == np.arange(340)
        hung_ok = Pp == np.arange(340)
        pc_m = precision_coverage(margin, arg_ok)
        prec_rows.append(
            {
                "mouse": mouse,
                "snr": "R8_pooled",
                "method": "margin",
                **pc_m,
                "cycle3_closed_cov%": float("nan"),
                "cycle3_closed_prec%": float("nan"),
            }
        )

        # CTRL_DISJOINT_R4
        feats_d = [train_feats(mouse, 0, A), train_feats(mouse, 1, B), train_feats(mouse, 2, C), train_feats(mouse, 3, A)]
        r_d = eval_within(mouse, "CTRL_DISJOINT_R4", feats_d, T_fit[mouse], ((0, 1), (1, 2), (2, 0)))
        within_rows.append(
            {
                "mouse": mouse,
                "regime": "CTRL_DISJOINT_R4",
                "cycle3_argmax%": r_d["cycle3_argmax%"],
                "cycle3_hungarian%": r_d["cycle3_hungarian%"],
                "top1_top2_zmargin": r_d["top1_top2_zmargin"],
                "split_half_perm_agree%": float("nan"),
            }
        )
        within_detail[(mouse, "CTRL_DISJOINT_R4")] = r_d

        # T1_R4 / T1_R20
        for regime, reps in (("T1_R4", r4_idx), ("T1_R20", np.arange(20))):
            feats_t = [t1_feats(mouse, s, reps) for s in range(4)]
            r_t = eval_within(mouse, regime, feats_t, T_full[mouse], ((0, 1), (1, 2), (2, 0)))
            # split-half perm agree on T1_R20 only (s1↔s2)
            sh = float("nan")
            if regime == "T1_R20":
                f_h1 = [t1_feats(mouse, s, h1_idx) for s in range(4)]
                f_h2 = [t1_feats(mouse, s, h2_idx) for s in range(4)]
                _, _, P_h1 = build_affinity(f_h1[0], f_h1[1], None)
                _, _, P_h2 = build_affinity(f_h2[0], f_h2[1], None)
                sh = split_half_perm_agree(P_h1, P_h2)
            within_rows.append(
                {
                    "mouse": mouse,
                    "regime": regime,
                    "cycle3_argmax%": r_t["cycle3_argmax%"],
                    "cycle3_hungarian%": r_t["cycle3_hungarian%"],
                    "top1_top2_zmargin": r_t["top1_top2_zmargin"],
                    "split_half_perm_agree%": sh,
                }
            )
            within_detail[(mouse, regime)] = r_t

    # ---- Cross-mouse ----
    print("[exp86] cross-mouse…", flush=True)
    for regime, builder, use_full in (
        ("CTRL_SAME_R4", lambda: (A, A), False),
        ("CTRL_DISJOINT_R4", lambda: (A, B), False),
        ("T1_R4", None, True),
        ("T1_R20", None, True),
    ):
        if regime.startswith("CTRL"):
            g1, g2 = builder()
            # cycle: m1_s1 → m2_s1 → m1_s2 → m1_s1
            X_m1s1 = train_feats("mice1", 0, g1)
            X_m2s1 = train_feats("mice2", 0, g2 if regime.endswith("DISJOINT_R4") else g1)
            X_m1s2 = train_feats("mice1", 1, g1)
            # affinities
            _, W12, P12 = xm_affinity(X_m1s1, X_m2s1, 0, use_full)  # m1s1 → m2s1
            # m2s1 → m1s2: translate m2→m1 on sess1 model applied to X_m2s1, compare to X_m1s2
            # Use sess-averaged bidirectional via sess0/1 models
            p_m2_to_m1 = apply_translator(T_xm_fit[(0, "21")], X_m2s1)
            W23 = double_center(whitened_cosine(p_m2_to_m1, X_m1s2))
            P23 = hungarian_perm(W23)
            _, W31, P31 = build_affinity(X_m1s2, X_m1s1, None)  # within-mice1 direct
            cyc_a = cycle3_argmax(W12, W23, W31)
            cyc_h = cycle3_hungarian(P12, P23, P31)
            zm = top1_top2_zmargin(W12)
            sh = float("nan")
        else:
            reps = r4_idx if regime == "T1_R4" else np.arange(20)
            X_m1s1 = t1_feats("mice1", 0, reps)
            X_m2s1 = t1_feats("mice2", 0, reps)
            X_m1s2 = t1_feats("mice1", 1, reps)
            _, W12, P12 = xm_affinity(X_m1s1, X_m2s1, 0, True)
            p_m2_to_m1 = apply_translator(T_xm_full[(0, "21")], X_m2s1)
            W23 = double_center(whitened_cosine(p_m2_to_m1, X_m1s2))
            P23 = hungarian_perm(W23)
            _, W31, P31 = build_affinity(X_m1s2, X_m1s1, None)
            cyc_a = cycle3_argmax(W12, W23, W31)
            cyc_h = cycle3_hungarian(P12, P23, P31)
            zm = top1_top2_zmargin(W12)
            sh = float("nan")
            if regime == "T1_R20":
                # split-half m1_s1 ↔ m2_s1
                _, _, Ph1 = xm_affinity(t1_feats("mice1", 0, h1_idx), t1_feats("mice2", 0, h1_idx), 0, True)
                _, _, Ph2 = xm_affinity(t1_feats("mice1", 0, h2_idx), t1_feats("mice2", 0, h2_idx), 0, True)
                sh = split_half_perm_agree(Ph1, Ph2)
        xm_rows.append(
            {
                "regime": regime,
                "xm_cycle3_argmax%": cyc_a,
                "xm_cycle3_hungarian%": cyc_h,
                "xm_zmargin": zm,
                "split_half_perm_agree%": sh,
            }
        )

    # ---- Verdict ----
    def get_within(mouse, regime, key):
        for r in within_rows:
            if r["mouse"] == mouse and r["regime"] == regime:
                return r[key]
        return float("nan")

    # Aggregate mice mean for T1 vs controls
    def mean_key(regime, key):
        return float(np.mean([get_within(m, regime, key) for m in ("mice1", "mice2")]))

    same_h = mean_key("CTRL_SAME_R4", "cycle3_hungarian%")
    disc_h = mean_key("CTRL_DISJOINT_R4", "cycle3_hungarian%")
    t1r4_h = mean_key("T1_R4", "cycle3_hungarian%")
    t1r20_h = mean_key("T1_R20", "cycle3_hungarian%")
    same_z = mean_key("CTRL_SAME_R4", "top1_top2_zmargin")
    disc_z = mean_key("CTRL_DISJOINT_R4", "top1_top2_zmargin")
    t1r4_z = mean_key("T1_R4", "top1_top2_zmargin")

    xm_same = next(r for r in xm_rows if r["regime"] == "CTRL_SAME_R4")
    xm_disc = next(r for r in xm_rows if r["regime"] == "CTRL_DISJOINT_R4")
    xm_t1r4 = next(r for r in xm_rows if r["regime"] == "T1_R4")
    xm_t1r20 = next(r for r in xm_rows if r["regime"] == "T1_R20")

    # UNLOCK if T1_R4 matches SAME (far above DISJOINT) AND T1_R20 hungarian >= 40%
    matches_same = (t1r4_h > disc_h + 10.0) and (abs(t1r4_h - same_h) < abs(t1r4_h - disc_h))
    matches_same = matches_same and (t1r4_z > 0.5 * (same_z + disc_z))
    tracks_disjoint = (abs(t1r4_h - disc_h) < abs(t1r4_h - same_h)) and (t1r20_h < 10.0)

    within_strong = same_h >= 20.0 and t1r4_h >= 15.0
    xm_strong = xm_t1r20["xm_cycle3_hungarian%"] >= 20.0 or xm_same["xm_cycle3_hungarian%"] >= 20.0

    control_alive = same_h >= max(10.0, disc_h + 5.0)
    if matches_same and t1r20_h >= 40.0 and control_alive:
        verdict = "UNLOCK_T1_SYNC"
    elif control_alive and within_strong and (t1r4_h > disc_h + 5) and not xm_strong:
        verdict = "SAME_MOUSE_ONLY"
    elif control_alive and tracks_disjoint and t1r20_h < 15.0:
        verdict = "NO_OVERLAP_KILL"
    elif not control_alive:
        # Controls themselves near chance → cannot certify public overlap; no unlock path
        verdict = "NO_OVERLAP_KILL"
        report["verdict_note"] = (
            "CTRL_SAME_R4 fails to beat CTRL_DISJOINT (aligner/features too weak for ≥85% link "
            "precision). T1 also near-chance — do NOT pursue 8-block Task1 sync with this stack; "
            "not a geometric proof of glyph non-overlap."
        )
    else:
        if t1r4_h > disc_h + 5 and t1r20_h >= 15:
            verdict = "SAME_MOUSE_ONLY" if xm_t1r20["xm_cycle3_hungarian%"] < 15 else "UNLOCK_T1_SYNC"
        else:
            verdict = "NO_OVERLAP_KILL"

    report["within_mouse"] = within_rows
    report["cross_mouse"] = xm_rows
    report["precision_coverage"] = prec_rows
    report["aggregates"] = {
        "same_h": same_h,
        "disc_h": disc_h,
        "t1r4_h": t1r4_h,
        "t1r20_h": t1r20_h,
        "same_z": same_z,
        "disc_z": disc_z,
        "t1r4_z": t1r4_z,
        "chance_cycle3%": 100.0 / 340.0,
    }
    report["verdict"] = verdict
    report["wall_s"] = time.time() - t0

    (OUT / "diag.json").write_text(json.dumps(report, indent=2, default=float))

    # ---- Print 3 tables + verdict ----
    def fmt(x):
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "  n/a"
        return f"{x:6.2f}"

    lines = [
        "# EXP86_DIAG — TRANSDUCTIVE_DIAGNOSTIC",
        "",
        f"`ALLOW_KAGGLE_SUBMIT=False` · wall={report['wall_s']:.1f}s · chance cycle3={100/340:.2f}%",
        "",
        "## 1) Within-Mouse 3-Cycle Closure & Margin",
        "",
        "| mouse | regime | cycle3_argmax% | cycle3_hungarian% | top1_top2_zmargin | split_half_perm_agree% |",
        "|---|---|---:|---:|---:|---:|",
    ]
    print("\n=== 1) Within-Mouse 3-Cycle Closure & Margin ===")
    print(f"{'mouse':7s} {'regime':18s} {'cyc_arg%':>8s} {'cyc_hun%':>8s} {'zmargin':>8s} {'splitH%':>8s}")
    for r in within_rows:
        print(
            f"{r['mouse']:7s} {r['regime']:18s} {r['cycle3_argmax%']:8.2f} "
            f"{r['cycle3_hungarian%']:8.2f} {r['top1_top2_zmargin']:8.3f} "
            f"{fmt(r['split_half_perm_agree%']):>8s}"
        )
        lines.append(
            f"| {r['mouse']} | {r['regime']} | {r['cycle3_argmax%']:.2f} | {r['cycle3_hungarian%']:.2f} | "
            f"{r['top1_top2_zmargin']:.3f} | {fmt(r['split_half_perm_agree%']).strip()} |"
        )

    print("\n=== 2) Cross-Mouse (mice1 ↔ mice2) Closure & Margin ===")
    print(f"{'regime':18s} {'xm_arg%':>8s} {'xm_hun%':>8s} {'xm_zm':>8s} {'splitH%':>8s}")
    lines += [
        "",
        "## 2) Cross-Mouse Closure & Margin",
        "",
        "| regime | xm_cycle3_argmax% | xm_cycle3_hungarian% | xm_zmargin | split_half_perm_agree% |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in xm_rows:
        print(
            f"{r['regime']:18s} {r['xm_cycle3_argmax%']:8.2f} {r['xm_cycle3_hungarian%']:8.2f} "
            f"{r['xm_zmargin']:8.3f} {fmt(r['split_half_perm_agree%']):>8s}"
        )
        lines.append(
            f"| {r['regime']} | {r['xm_cycle3_argmax%']:.2f} | {r['xm_cycle3_hungarian%']:.2f} | "
            f"{r['xm_zmargin']:.3f} | {fmt(r['split_half_perm_agree%']).strip()} |"
        )

    print("\n=== 3) Ground-Truth Precision-vs-Coverage (CTRL_SAME_340) ===")
    print(
        f"{'mouse':7s} {'snr':10s} {'method':22s} "
        f"{'p10':>6s} {'p25':>6s} {'p50':>6s} {'p75':>6s} {'p100':>6s} "
        f"{'cycCov':>7s} {'cycPrec':>7s}"
    )
    lines += [
        "",
        "## 3) Precision-vs-Coverage on CTRL_SAME_340",
        "",
        "| mouse | snr | method | prec@10% | prec@25% | prec@50% | prec@75% | prec@100% | cycle3_closed_cov% | cycle3_closed_prec% |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in prec_rows:
        print(
            f"{r['mouse']:7s} {r['snr']:10s} {r['method']:22s} "
            f"{r['prec@10%']:6.1f} {r['prec@25%']:6.1f} {r['prec@50%']:6.1f} "
            f"{r['prec@75%']:6.1f} {r['prec@100%']:6.1f} "
            f"{fmt(r['cycle3_closed_cov%']):>7s} {fmt(r['cycle3_closed_prec%']):>7s}"
        )
        lines.append(
            f"| {r['mouse']} | {r['snr']} | {r['method']} | {r['prec@10%']:.1f} | {r['prec@25%']:.1f} | "
            f"{r['prec@50%']:.1f} | {r['prec@75%']:.1f} | {r['prec@100%']:.1f} | "
            f"{fmt(r['cycle3_closed_cov%']).strip()} | {fmt(r['cycle3_closed_prec%']).strip()} |"
        )

    print(f"\n=== VERDICT: {verdict} ===")
    print(
        f"  aggregates: SAME_h={same_h:.2f} DISJOINT_h={disc_h:.2f} "
        f"T1_R4_h={t1r4_h:.2f} T1_R20_h={t1r20_h:.2f}"
    )
    if report.get("verdict_note"):
        print(f"  note: {report['verdict_note']}")
    lines += [
        "",
        f"## Verdict: `{verdict}`",
        "",
        f"Aggregates: `{report['aggregates']}`",
        "",
    ]
    if report.get("verdict_note"):
        lines += [f"Note: {report['verdict_note']}", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    print(f"[exp86] wrote {OUT/'diag.json'} wall={report['wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
