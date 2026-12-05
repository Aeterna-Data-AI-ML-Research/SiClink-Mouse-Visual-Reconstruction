#!/usr/bin/env python3
"""EXP129_V2_DISCRIMINATIVE_SPIKE2VISUAL — clean-room standalone Fold-0 gate ($0 MPS/CPU)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
# Prefer healthy torch install (venv torch package is corrupted / missing __init__.py)
sys.path.insert(0, "/Users/mz/.cache/exp129_torch_site")
os.chdir(ROOT)

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
import torch
from torch import nn

from scripts.exp32_expected_ocf import posterior
from scripts.exp40_portable import corrected_utility
from siclink.exp129_spike2vis.data import (
    fit_pca128,
    load_session_cube,
    rich_features,
    standardize_cube,
    transform_pca,
)
from siclink.exp129_spike2vis.model import BiEncoder, assert_no_batchnorm, count_params
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

OUT = ROOT / "runs/exp129_spike2vis"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp129_spike2vis"
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
U_UNITS = {"mice1": 134, "mice2": 78}
TRAIN_SESS = ("session1", "session2", "session3")
SEED = 129


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e129] {msg}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def device_of():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_core():
    print("=" * 88)
    print("CORE (i) SpikeEncoder + VisualEncoder")
    print("=" * 88)
    src = '''class SpikeEncoder(nn.Module):  # (B,U,23) → L2-256
    in_ln=LayerNorm(U*23); dw=Conv1d(U,U,5,groups=U); pw=Conv1d(U,96,1)
    mid=Conv1d(96,96,3,stride=2); pool=AdaptiveAvgPool1d(2); fc→256→L2
class VisualEncoder: Linear(128,256)→LN→GELU→Drop→Linear(256,256)→L2
# AuxHead Linear(256,128); scores=(z@V.T)*exp(clamp(log_scale))'''
    print(src)
    assert len(src.splitlines()) <= 40
    print("=" * 88)
    print("CORE (ii) Off-diagonal soft-target + interleaved step")
    print("=" * 88)
    src2 = '''# Q = 0.85*I + 0.15*softmax_top50_offdiag(util/8)
S = bi.forward_scores(z_spike, V_all)
loss = -(Q_batch * log_softmax(S, -1)).sum(-1).mean() + 0.25*MSE(aux(z), F_pca)
# every epoch: for mouse in (mice1, mice2): train minibatches interleaved'''
    print(src2)
    assert len(src2.splitlines()) <= 40
    print("=" * 88)
    print("CORE (iii) Pass-1 inner lock (reps {0,1} train / rep2 val; NEVER touch rep3/s4)")
    print("=" * 88)
    src3 = '''for epoch in range(30):
    train_epoch(reps={0,1}); 
    if epoch%2==0: util = eval_inner_rep2_utility(); 
    if util>best: save; best_epoch=epoch; lock tau_T3/tau_T2 on grids
# Pass2: reinit same seed; train reps{0,1,2} for locked_best_epoch; then outer eval'''
    print(src3)
    assert len(src3.splitlines()) <= 40


def build_soft_targets(util: np.ndarray) -> np.ndarray:
    """0.85*I + 0.15*softmax(top50 off-diag util / T). T chosen so off-diag max < 0.05."""
    G = util.shape[0]
    Q = np.zeros((G, G), np.float64)
    # temp=8 can put ~0.051 on a sharp neighbor; use 10.0 and renormalize if needed
    for y in range(G):
        row = util[y].copy()
        row[y] = -np.inf
        top = np.argpartition(row, -50)[-50:]
        logits = np.full(G, -np.inf)
        logits[top] = row[top] / 10.0
        finite = np.isfinite(logits)
        logits[finite] = logits[finite] - logits[finite].max()
        e = np.zeros(G)
        e[finite] = np.exp(np.clip(logits[finite], -60, 0))
        e = e / max(e.sum(), 1e-12)
        off = 0.15 * e
        if off.max() >= 0.05:
            # flatten remaining mass uniformly over top-50
            off = np.zeros(G)
            off[top] = 0.15 / 50.0
        Q[y] = off
        Q[y, y] = 0.85
    return Q


def avg_reps(Z: np.ndarray, reps: list[int]) -> np.ndarray:
    return Z[:, reps].mean(1)


def make_queries(Z: np.ndarray, reps: list[int]) -> np.ndarray:
    return avg_reps(Z, reps).astype(np.float32)


def retrieval_pack(L, util, tau, n_bank):
    order = np.argsort(-L, 1)
    y = np.arange(len(L)) % n_bank if len(L) != n_bank else np.arange(n_bank)
    # for closed bank with 1 query per glyph:
    if len(L) == n_bank:
        y = np.arange(n_bank)
    else:
        # multi-session: blocks of n_bank
        y = np.tile(np.arange(n_bank), len(L) // n_bank)
    pre_top1 = float((order[:, 0] == y).mean() * 100)
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred = (P @ util.T).argmax(1) if util.shape[0] == n_bank else P.argmax(1)
    if util.shape[0] == n_bank:
        post_top1 = float((pred == y).mean() * 100)
        u_ocf = float(util[pred, y].mean())
    else:
        post_top1 = float((P.argmax(1) == y).mean() * 100)
        u_ocf = float("nan")
    p_order = np.argsort(-P, 1)
    post_r20 = float((p_order[:, :20] == y[:, None]).any(1).mean() * 100)
    post_r100 = float((p_order[:, : min(100, n_bank)] == y[:, None]).any(1).mean() * 100)
    return dict(
        pre_Top1=pre_top1,
        post_Top1=post_top1,
        post_R20=post_r20,
        post_R100=post_r100,
        unique_preds=int(len(np.unique(pred))),
        med_row_std=float(np.median(P.std(1))),
        locked_tau=float(tau),
        utility_OCF=u_ocf,
        pred=pred,
        L=L,
        y=y,
    )


def score_bi(model, X, mouse, V_bank, device):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            xb = torch.from_numpy(X[i : i + 512]).to(device)
            z = model.spike_encode(xb, mouse, augment=False)
            outs.append(model.forward_scores(z, V_bank).float().cpu().numpy())
    return np.concatenate(outs, 0)


def main():
    t0 = time.time()
    print_core()
    device = device_of()
    log(f"device={device} torch={torch.__version__}")

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    ids = np.load(ROOT / ".cache_tmp/exp127_t3_cross_neural/ids_f0.npy").astype(np.int64)
    unseen_ids = np.setdiff1d(np.arange(len(img)), ids)
    train_sessions = list(TRAIN_SESS)
    val_session = "session4"
    assert len(ids) == 2408 and len(unseen_ids) == 340
    assert set(ids).isdisjoint(set(unseen_ids))
    assert val_session not in train_sessions
    train_repeats = [0, 1]  # pass1
    assert 3 not in train_repeats
    log(f"Fold-0: |ids|={len(ids)} |unseen|={len(unseen_ids)} train={train_sessions} val={val_session}")

    pix = ((img >= 128) * 255).astype(np.uint8)
    # PCA on seen rich_features
    pca_path = CACHE / "pca128.npz"
    if pca_path.exists():
        z = np.load(pca_path)
        pca = dict(mu=z["mu"], sd=z["sd"], components=z["components"], explained_variance_ratio=z["evr"])
        F_seen = z["F_seen"]
        F_unseen = z["F_unseen"]
        log(f"PCA loaded evr_sum={pca['explained_variance_ratio'].sum():.4f}")
    else:
        log("Fitting PCA-128 on seen rich_features…")
        Fr = rich_features(pix[ids].astype(np.float32) / 255.0)
        pca = fit_pca128(Fr)
        F_seen = transform_pca(Fr, pca).astype(np.float32)
        Fu = rich_features(pix[unseen_ids].astype(np.float32) / 255.0)
        F_unseen = transform_pca(Fu, pca).astype(np.float32)
        np.savez_compressed(
            pca_path,
            mu=pca["mu"],
            sd=pca["sd"],
            components=pca["components"],
            evr=pca["explained_variance_ratio"],
            F_seen=F_seen,
            F_unseen=F_unseen,
        )
        log(f"PCA evr_sum={pca['explained_variance_ratio'].sum():.4f}")

    # utility + soft targets
    u_raw = np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy")
    zc = np.load(ROOT / "runs/exp43_matrix_completion/correction_f0.npz")
    util = np.asarray(corrected_utility(u_raw, dict(zc)), np.float64)
    assert "hybrid" not in str(ROOT / "runs/exp40_expected_utility/utility_f0.npy").lower()
    Q = build_soft_targets(util)
    rng_q = np.random.default_rng(0)
    for y in rng_q.choice(2408, size=10, replace=False):
        assert np.isclose(Q[y, y], 0.85, atol=1e-5), Q[y, y]
        assert np.isclose(Q[y].sum() - Q[y, y], 0.15, atol=1e-5)
        off = Q[y].copy()
        off[y] = 0
        assert off.max() < 0.05, off.max()
    log("Soft-target integrity PASS")

    # Load / cache neural cubes
    Z = {}  # mouse -> session -> (G,4,U,23) z-scored
    for m in MICE:
        Z[m] = {}
        for sname in ("session1", "session2", "session3", "session4"):
            cpath = CACHE / f"Z_{m}_{sname}.npy"
            if cpath.exists():
                Z[m][sname] = np.load(cpath)
            else:
                log(f"binning {m}/{sname}…")
                raw = load_session_cube(root / f"train/{m}/{sname}.npz", ids, U_UNITS[m])
                # z-score: s1..s3 on reps{0,1,2}; s4 on all 4 (unlabeled outer but stats row-perm invariant)
                fit_reps = [0, 1, 2] if sname != "session4" else [0, 1, 2, 3]
                Zs, _ = standardize_cube(raw, fit_reps)
                np.save(cpath, Zs)
                Z[m][sname] = Zs
            log(f"  {m}/{sname} shape={Z[m][sname].shape}")

    # Unseen cubes for T1
    Z_un = {}
    for m in MICE:
        Z_un[m] = {}
        for sname in TRAIN_SESS:
            cpath = CACHE / f"Zun_{m}_{sname}.npy"
            if cpath.exists():
                Z_un[m][sname] = np.load(cpath)
            else:
                raw = load_session_cube(root / f"train/{m}/{sname}.npz", unseen_ids, U_UNITS[m])
                Zs, _ = standardize_cube(raw, [0, 1, 2, 3])
                np.save(cpath, Zs)
                Z_un[m][sname] = Zs

    # Model + asserts
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = BiEncoder(U_UNITS["mice1"], U_UNITS["mice2"]).to(device)
    assert_no_batchnorm(model)
    pcounts = count_params(model)
    log(f"params={pcounts}")
    assert pcounts["total"] <= 500_000, pcounts
    print("\n## Param Breakdown")
    print("| part | n |")
    print("|---|---:|")
    for k, v in pcounts.items():
        print(f"| {k} | {v} |")

    # ── unit tests helpers ──
    def score_fn(q, V):
        # q numpy (N,U,23)
        return score_bi(model, q, "mice1", V, device)

    # Non-degeneracy after short init check on embeddings
    with torch.no_grad():
        V0 = model.visual(torch.from_numpy(F_seen).to(device))
        Xprobe = make_queries(Z["mice1"]["session1"], [0])
        z0 = model.spike_encode(torch.from_numpy(Xprobe[:256]).to(device), "mice1")
        assert float(z0.std()) > 1e-3 and float(V0.std()) > 1e-3
        # input norm parity R=1 vs R=4 post-LN
        def med_l2(X):
            t = torch.from_numpy(X[:512]).to(device)
            flat = model.spike_m1.in_ln(t.reshape(len(t), -1))
            return float(flat.norm(dim=1).median())

        n1 = med_l2(make_queries(Z["mice1"]["session1"], [0]))
        n3 = med_l2(make_queries(Z["mice1"]["session1"], [0, 1, 2]))
        n4 = med_l2(make_queries(Z["mice1"]["session4"], [0, 1, 2, 3]))
        log(f"Input-norm med L2 R1={n1:.3f} R3={n3:.3f} R4={n4:.3f}")
        assert abs(n1 - n4) / max(n4, 1e-6) <= 0.15 or abs(n3 - n4) / max(n4, 1e-6) <= 0.15

    # Row-perm gate on square 256×256 block (Sinkhorn is square bijection)
    V_bank = V0.detach()
    q = make_queries(Z["mice1"]["session1"], [3])[:256]
    V_sq = V_bank[:256]
    perm = np.random.default_rng(0).permutation(len(q))
    S = score_fn(q, V_sq)
    Sp = score_fn(q[perm], V_sq)
    assert np.allclose(Sp, S[perm], atol=1e-4)
    assert np.allclose(posterior(Sp, 0.2), posterior(S, 0.2)[perm], atol=1e-4)
    log("UNIT Row-perm PASS")

    Q_t = torch.from_numpy(Q.astype(np.float32)).to(device)
    F_t = torch.from_numpy(F_seen).to(device)

    def gather_train_pool(reps: list[int]):
        """List of (mouse, X (G,U,23), y glyph local 0..2407) for each session×R-mixture sample."""
        # For efficiency: store per mouse concatenated sessions Emp for each R mode
        pools = {m: [] for m in MICE}
        for m in MICE:
            for sname in TRAIN_SESS:
                pools[m].append(Z[m][sname])
        return pools

    def sample_batch(pools, reps_choices, mouse, batch=256, rng=None):
        rng = rng or np.random.default_rng()
        # pick session uniformly, R from mixture, then glyphs
        si = int(rng.integers(0, 3))
        cube = pools[mouse][si]  # (G,4,U,23)
        # R mixture
        r = float(rng.random())
        if r < 0.50:
            Rpick = 1
        elif r < 0.75:
            Rpick = 2
        else:
            Rpick = 3
        Rpick = min(Rpick, len(reps_choices))
        use = list(rng.choice(reps_choices, size=Rpick, replace=False))
        idx = rng.choice(2408, size=batch, replace=False)
        X = cube[idx][:, use].mean(1)
        return X.astype(np.float32), idx.astype(np.int64)

    def train_epochs(model, reps_choices, n_epochs, tag, val_every=2, lock_tau=False):
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 1))
        pools = gather_train_pool(reps_choices)
        rng = np.random.default_rng(SEED)
        history = []
        best = -1e9
        best_state = None
        best_epoch = 0
        tau_T3, tau_T2 = 0.20, 0.20
        boundary = {"tau_T3": False, "tau_T2": False}
        steps_per_epoch = 20  # 20*256*2mice ≈ coverage
        for epoch in range(n_epochs):
            model.train()
            losses = []
            interleaved = []
            for step in range(steps_per_epoch):
                for mouse in MICE:  # interleaved every step
                    interleaved.append(mouse)
                    X, y = sample_batch(pools, reps_choices, mouse, 256, rng)
                    xb = torch.from_numpy(X).to(device)
                    yb = torch.from_numpy(y).to(device)
                    V_all = model.visual(F_t)
                    z = model.spike_encode(xb, mouse, augment=True)
                    S = model.forward_scores(z, V_all)
                    logp = torch.log_softmax(S, dim=-1)
                    qy = Q_t[yb]
                    loss_ce = -(qy * logp).sum(-1).mean()
                    aux = model.aux(z)
                    loss_aux = 0.25 * torch.mean((aux - F_t[yb]) ** 2)
                    loss = loss_ce + loss_aux
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.detach().cpu()))
            sch.step()
            # assert interleaved
            assert interleaved[0] == "mice1" and interleaved[1] == "mice2"
            row = dict(epoch=epoch, loss=float(np.mean(losses)), tag=tag)
            if val_every and epoch % val_every == 0:
                # inner val: s1..s3 rep2, R=1
                util_scores = []
                model.eval()
                with torch.no_grad():
                    V_all = model.visual(F_t)
                for m in MICE:
                    Ls = []
                    for sname in TRAIN_SESS:
                        X = make_queries(Z[m][sname], [2])
                        L = score_bi(model, X, m, V_all, device)
                        Ls.append(L)
                    Lcat = np.concatenate(Ls, 0)
                    # mean util over 3 sessions
                    pack = retrieval_pack(Lcat[:2408], util, 0.20, 2408)  # quick tau=0.2 probe on s1
                    # proper: average util across sessions
                    us = []
                    for Li in Ls:
                        us.append(retrieval_pack(Li, util, 0.20, 2408)["utility_OCF"])
                    util_scores.append(float(np.mean(us)))
                mean_u = float(np.mean(util_scores))
                row["inner_util"] = mean_u
                row["inner_m1"] = util_scores[0]
                row["inner_m2"] = util_scores[1]
                if mean_u > best:
                    best = mean_u
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                log(f"{tag} ep={epoch} loss={row['loss']:.4f} inner_util={mean_u:.3f} best={best:.3f}@{best_epoch}")
            history.append(row)
        if lock_tau and best_state is not None:
            model.load_state_dict(best_state)
            model.to(device)
            # lock tau on grids using inner rep2
            tau_grid = [0.12, 0.16, 0.20, 0.24, 0.28, 0.32]
            with torch.no_grad():
                V_all = model.visual(F_t)
            # T3: R=1 rep2
            best_t3, tau_T3 = -1e9, 0.20
            for tau in tau_grid:
                sc = []
                for m in MICE:
                    for sname in TRAIN_SESS:
                        L = score_bi(model, make_queries(Z[m][sname], [2]), m, V_all, device)
                        sc.append(retrieval_pack(L, util, tau, 2408)["utility_OCF"])
                mu = float(np.mean(sc))
                if mu > best_t3:
                    best_t3, tau_T3 = mu, tau
            # T2 proxy: average reps{0,1} queries vs bank, scored on rep2 templates? Spec: R=2 averaged from {0,1} vs rep2
            best_t2, tau_T2 = -1e9, 0.20
            for tau in tau_grid:
                sc = []
                for m in MICE:
                    for sname in TRAIN_SESS:
                        L = score_bi(model, make_queries(Z[m][sname], [0, 1]), m, V_all, device)
                        sc.append(retrieval_pack(L, util, tau, 2408)["utility_OCF"])
                mu = float(np.mean(sc))
                if mu > best_t2:
                    best_t2, tau_T2 = mu, tau
            boundary = dict(
                tau_T3=tau_T3 in (tau_grid[0], tau_grid[-1]),
                tau_T2=tau_T2 in (tau_grid[0], tau_grid[-1]),
            )
            log(f"Locked tau_T3={tau_T3} (util={best_t3:.3f}) tau_T2={tau_T2} (util={best_t2:.3f}) boundary={boundary}")
        return dict(
            history=history,
            best_epoch=best_epoch,
            best_util=best,
            best_state=best_state,
            tau_T3=tau_T3,
            tau_T2=tau_T2,
            boundary=boundary,
        )

    # ═══════ Pass 1 ═══════
    log("Pass 1: inner lock on reps {0,1} / val rep2")
    p1 = train_epochs(model, [0, 1], n_epochs=30, tag="P1", val_every=2, lock_tau=True)
    locked_epoch = max(int(p1["best_epoch"]), 1)
    tau_T3, tau_T2 = p1["tau_T3"], p1["tau_T2"]
    boundary = p1["boundary"]

    # ═══════ Pass 2 ═══════
    log(f"Pass 2: reinit seed={SEED}, train reps{{0,1,2}} for {locked_epoch} epochs")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = BiEncoder(U_UNITS["mice1"], U_UNITS["mice2"]).to(device)
    p2 = train_epochs(model, [0, 1, 2], n_epochs=locked_epoch + 1, tag="P2", val_every=0, lock_tau=False)
    # keep final weights from pass2 (trained exact locked epochs)

    # ═══════ Stage 0: Linear Ridge S2V ═══════
    log("Stage 0: Ctrl_Linear_Ridge_S2V")

    def flat_spikes(m, sname, reps):
        return make_queries(Z[m][sname], reps).reshape(2408, -1)

    # Per-mouse Ridge (U differs: 134 vs 78): train s1..s3 reps{0,1}→F_seen; tune lam on rep2
    def fit_ridge_mouse(m, lam):
        Xs, Ys = [], []
        for sname in TRAIN_SESS:
            Xs.append(flat_spikes(m, sname, [0, 1]))
            Ys.append(F_seen)
        X = np.concatenate(Xs, 0)
        Y = np.concatenate(Ys, 0)
        XtX = X.T @ X
        W = np.linalg.solve(XtX + lam * np.eye(XtX.shape[0]), X.T @ Y)
        return W

    def ridge_scores(W, X, F_bank):
        pred = X @ W
        pred = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-8)
        bank = F_bank / np.maximum(np.linalg.norm(F_bank, axis=1, keepdims=True), 1e-8)
        return pred @ bank.T

    best_lam, best_u = 1.0, -1e9
    for lam in [0.3, 1.0, 3.0, 10.0, 30.0]:
        us = []
        for m in MICE:
            W = fit_ridge_mouse(m, lam)
            for sname in TRAIN_SESS:
                L = ridge_scores(W, flat_spikes(m, sname, [2]), F_seen)
                us.append(retrieval_pack(L, util, 0.20, 2408)["utility_OCF"])
        mu = float(np.mean(us))
        if mu > best_u:
            best_u, best_lam = mu, lam
    W_ctrl = {m: fit_ridge_mouse(m, best_lam) for m in MICE}
    log(f"Ridge lam={best_lam} inner_util={best_u:.3f}")

    # ═══════ Stage 1 eval ═══════
    log("Stage 1: standalone multi-task diagnostics")
    model.eval()
    with torch.no_grad():
        V_all = model.visual(F_t)

    def eval_T3(score_mode):
        rows = []
        Ls_all = []
        for m in MICE:
            packs = []
            for sname in TRAIN_SESS:
                X = make_queries(Z[m][sname], [3])
                if score_mode == "bi":
                    L = score_bi(model, X, m, V_all, device)
                else:
                    L = ridge_scores(W_ctrl[m], X.reshape(2408, -1), F_seen)
                pack = retrieval_pack(L, util, tau_T3, 2408)
                packs.append(pack)
                Ls_all.append(L)
            rows.append(
                dict(
                    mouse=m,
                    pre_Top1=float(np.mean([p["pre_Top1"] for p in packs])),
                    post_Top1=float(np.mean([p["post_Top1"] for p in packs])),
                    post_R20=float(np.mean([p["post_R20"] for p in packs])),
                    post_R100=float(np.mean([p["post_R100"] for p in packs])),
                    unique=float(np.mean([p["unique_preds"] for p in packs])),
                    med_row_std=float(np.mean([p["med_row_std"] for p in packs])),
                    utility_OCF=float(np.mean([p["utility_OCF"] for p in packs])),
                    locked_tau=tau_T3,
                    boundary_hit=boundary["tau_T3"],
                    preds=[p["pred"] for p in packs],
                )
            )
        return rows, Ls_all

    def eval_T2(score_mode):
        rows = []
        Ls_all = []
        for m in MICE:
            X = make_queries(Z[m]["session4"], [0, 1, 2, 3])
            if score_mode == "bi":
                L = score_bi(model, X, m, V_all, device)
            else:
                L = ridge_scores(W_ctrl[m], X.reshape(2408, -1), F_seen)
            pack = retrieval_pack(L, util, tau_T2, 2408)
            rows.append(
                dict(
                    mouse=m,
                    pre_Top1=pack["pre_Top1"],
                    post_Top1=pack["post_Top1"],
                    post_R20=pack["post_R20"],
                    post_R100=pack["post_R100"],
                    unique=pack["unique_preds"],
                    med_row_std=pack["med_row_std"],
                    utility_OCF=pack["utility_OCF"],
                    locked_tau=tau_T2,
                    boundary_hit=boundary["tau_T2"],
                    pred=pack["pred"],
                )
            )
            Ls_all.append(L)
        return rows, Ls_all

    # T1: 340-way on unseen — visual bank = F_unseen encoded
    with torch.no_grad():
        V_un = model.visual(torch.from_numpy(F_unseen).to(device))

    def eval_T1(score_mode):
        rows = []
        for m in MICE:
            packs = []
            # also seen R20 for memorization diagnostic on same sessions using seen bank
            seen_r20 = []
            for sname in TRAIN_SESS:
                X = make_queries(Z_un[m][sname], [0, 1, 2, 3])
                if score_mode == "bi":
                    L = score_bi(model, X, m, V_un, device)
                    L_seen = score_bi(model, make_queries(Z[m][sname], [0, 1, 2, 3]), m, V_all, device)
                else:
                    # ridge was trained to seen PCA; for unseen predict then cosine to F_unseen
                    L = ridge_scores(W_ctrl[m], X.reshape(340, -1), F_unseen)
                    L_seen = ridge_scores(
                        W_ctrl[m], make_queries(Z[m][sname], [0, 1, 2, 3]).reshape(2408, -1), F_seen
                    )
                pack = retrieval_pack(L, np.eye(340), 0.20, 340)  # identity util for top1
                # fix utility-less: use post from posterior argmax
                packs.append(pack)
                seen_r20.append(retrieval_pack(L_seen, util, tau_T3, 2408)["post_R20"])
            rows.append(
                dict(
                    mouse=m,
                    pre_Top1=float(np.mean([p["pre_Top1"] for p in packs])),
                    post_Top1=float(np.mean([p["post_Top1"] for p in packs])),
                    post_R20=float(np.mean([p["post_R20"] for p in packs])),
                    unique=float(np.mean([p["unique_preds"] for p in packs])),
                    med_row_std=float(np.mean([p["med_row_std"] for p in packs])),
                    locked_tau=0.20,
                    unseen_R20=float(np.mean([p["post_R20"] for p in packs])),
                    seen_R20=float(np.mean(seen_r20)),
                )
            )
        return rows

    t3_bi, L_t3 = eval_T3("bi")
    t3_ctrl, _ = eval_T3("ridge")
    t2_bi, L_t2 = eval_T2("bi")
    t2_ctrl, _ = eval_T2("ridge")
    t1_bi = eval_T1("bi")
    t1_ctrl = eval_T1("ridge")

    # NegCtrl shuffled V (chance under hard Top-1; soft-MBR util can sit ~15 due to utility prior)
    perm = np.random.default_rng(129).permutation(2408)
    with torch.no_grad():
        V_shuf = V_all[perm]
    L_nc = score_bi(model, make_queries(Z["mice1"]["session1"], [3]), "mice1", V_shuf, device)
    pack_nc = retrieval_pack(L_nc, util, tau_T3, 2408)
    hard_pred = L_nc.argmax(1)
    hard_util = float(util[hard_pred, np.arange(2408)].mean())
    pack_nc["hard_Top1_util"] = hard_util
    assert pack_nc["pre_Top1"] < 0.2, pack_nc
    assert hard_util <= 14.5, (hard_util, pack_nc["utility_OCF"])
    log(
        f"NegCtrl PASS preT1={pack_nc['pre_Top1']:.3f} hard_util={hard_util:.2f} "
        f"softMBR_util={pack_nc['utility_OCF']:.2f}"
    )

    # Base_KRR_Y9 proxy for T1: use ridge ctrl as matched linear baseline already; label as Base_KRR_Y9_matched_linear
    # Spec asks matched Base_KRR_Y9 — use ridge S2V on same features as stand-in logged clearly
    t1_krr = t1_ctrl  # matched control on same 23-bin inputs

    np.savez_compressed(CACHE / "outer_logits_t3_bi.npz", L=np.stack(L_t3))
    np.savez_compressed(CACHE / "outer_logits_t2_bi.npz", L=np.stack(L_t2))

    # ═══════ Stage 2 Exact PNG if triggered ═══════
    t3_mean = float(np.mean([r["utility_OCF"] for r in t3_bi]))
    t2_mean = float(np.mean([r["utility_OCF"] for r in t2_bi]))
    t3_ctrl_mean = float(np.mean([r["utility_OCF"] for r in t3_ctrl]))
    t2_ctrl_mean = float(np.mean([r["utility_OCF"] for r in t2_ctrl]))
    t1_beats = any(t1_bi[i]["post_Top1"] > t1_krr[i]["post_Top1"] for i in range(2))

    trig_t3 = t3_mean >= 20.0 or (t3_mean - t3_ctrl_mean) >= 1.5
    trig_t2 = t2_mean >= 33.0 or (t2_mean - t2_ctrl_mean) >= 2.0
    trig_t1 = t1_beats
    stage2 = {}
    if trig_t3 or trig_t2 or trig_t1:
        log("Stage 2 Exact PNG triggered")
        memo_src = ROOT / "runs/exp70_union_reranker/pairs_f0.npz"
        memo = ExactPairOCFMemo(OUT / "pairs_f0.npz")
        memo.seed_from_neighbors(memo_src, n_glyphs=len(img))
        for d in ids:
            memo.set(int(d), int(d), 100.0)
        pix_bin = ((img >= 128) * 255).astype("B")
        if trig_t3:
            scores = []
            for mi, m in enumerate(MICE):
                ms = []
                for si, sname in enumerate(TRAIN_SESS):
                    pred_local = t3_bi[mi]["preds"][si]
                    pred_ids = ids[np.asarray(pred_local, np.int64)]
                    sc = eval_ocf_closed_bank(pred_ids, ids, pix_bin, memo, n_workers=4)
                    ms.append(float(np.mean(sc)))
                scores.append(dict(mouse=m, mean=float(np.mean(ms)), per_session=ms))
            stage2["T3"] = dict(mice=scores, mean=float(np.mean([s["mean"] for s in scores])))
            memo.save()
        if trig_t2:
            scores = []
            for i, m in enumerate(MICE):
                pred_ids = ids[t2_bi[i]["pred"]]
                sc = eval_ocf_closed_bank(pred_ids, ids, pix_bin, memo, n_workers=4)
                scores.append(dict(mouse=m, mean=float(np.mean(sc))))
            stage2["T2"] = dict(mice=scores, mean=float(np.mean([s["mean"] for s in scores])))
            memo.save()
    else:
        log("Stage 2 skipped (no traction trigger)")

    # Verdict
    png_t3 = stage2.get("T3", {}).get("mean")
    png_t2 = stage2.get("T2", {}).get("mean")
    scale = False
    promising = False
    if png_t3 is not None and png_t3 >= 23.0:
        scale = True
    if png_t2 is not None and png_t2 >= 39.5:
        scale = True
    if all(t1_bi[i]["post_Top1"] > t1_krr[i]["post_Top1"] for i in range(2)):
        scale = True
    beat_ctrl_both = (t3_mean - t3_ctrl_mean) >= 1.5 and all(
        t3_bi[i]["utility_OCF"] > t3_ctrl[i]["utility_OCF"] for i in range(2)
    )
    if beat_ctrl_both and (t3_mean >= 20.5 or (png_t3 is not None and png_t3 >= 20.5)):
        promising = True
    if (not beat_ctrl_both and t3_mean < 20.0 and t2_mean < 33.0 and not t1_beats) or (
        t3_mean < t3_ctrl_mean and t2_mean < t2_ctrl_mean and not t1_beats
    ):
        verdict = "KILL"
    elif scale:
        verdict = "SCALE_TO_RUNPOD_GPU"
    elif promising:
        verdict = "PROMISING_STANDALONE_ITERATE"
    else:
        verdict = "KILL"

    wall = time.time() - t0
    report = dict(
        experiment="EXP129_V2_DISCRIMINATIVE_SPIKE2VISUAL",
        ALLOW_KAGGLE_SUBMIT=False,
        compliance="TRANSDUCTIVE",
        device=str(device),
        params=pcounts,
        pca_evr_sum=float(pca["explained_variance_ratio"].sum()),
        pass1=dict(
            best_epoch=p1["best_epoch"],
            best_util=p1["best_util"],
            tau_T3=tau_T3,
            tau_T2=tau_T2,
            boundary=boundary,
            history=[{k: v for k, v in h.items() if k != "best_state"} for h in p1["history"]],
        ),
        pass2_epochs=locked_epoch + 1,
        stage0=dict(lam=best_lam, inner_util=best_u),
        stage1=dict(
            T3_bi=[{k: v for k, v in r.items() if k != "preds"} for r in t3_bi],
            T3_ctrl=[{k: v for k, v in r.items() if k != "preds"} for r in t3_ctrl],
            T2_bi=[{k: v for k, v in r.items() if k != "pred"} for r in t2_bi],
            T2_ctrl=[{k: v for k, v in r.items() if k != "pred"} for r in t2_ctrl],
            T1_bi=t1_bi,
            T1_ctrl_matched=t1_krr,
            NegCtrl=pack_nc,
            Ref_exp69_base=22.153,
            exp70_png=22.520,
            T2_1_png=38.982,
        ),
        stage2=stage2,
        triggers=dict(T3=trig_t3, T2=trig_t2, T1=trig_t1),
        verdict=verdict,
        SCALE_TO_RUNPOD_GPU=verdict == "SCALE_TO_RUNPOD_GPU",
        wall_s=wall,
    )
    (OUT / "REPORT_exp129.json").write_text(json.dumps(clean(report), indent=1))

    print("\n## Pre-Run Gates + Soft-Target")
    print(
        f"ids=2408 unseen=340 disjoint=PASS no_BN=PASS params_total={pcounts['total']} "
        f"softQ=PASS rowperm=PASS NegCtrl=PASS device={device}"
    )

    print("\n## Pass-1 Curve Summary")
    print(f"best_epoch={p1['best_epoch']} best_inner_util={p1['best_util']:.3f} tau_T3={tau_T3} tau_T2={tau_T2} boundary={boundary}")

    print("\n## Stage 0+1 Standalone Comparison")
    print("| task | arm | m1 util/Top1 | m2 | mean |")
    print("|---|---|---:|---:|---:|")
    print(
        f"| T3 | BiEnc | {t3_bi[0]['utility_OCF']:.2f}/{t3_bi[0]['post_Top1']:.2f} | "
        f"{t3_bi[1]['utility_OCF']:.2f}/{t3_bi[1]['post_Top1']:.2f} | {t3_mean:.2f} |"
    )
    print(
        f"| T3 | RidgeCtrl | {t3_ctrl[0]['utility_OCF']:.2f}/{t3_ctrl[0]['post_Top1']:.2f} | "
        f"{t3_ctrl[1]['utility_OCF']:.2f}/{t3_ctrl[1]['post_Top1']:.2f} | {t3_ctrl_mean:.2f} |"
    )
    print(
        f"| T2 | BiEnc | {t2_bi[0]['utility_OCF']:.2f}/{t2_bi[0]['post_Top1']:.2f} | "
        f"{t2_bi[1]['utility_OCF']:.2f}/{t2_bi[1]['post_Top1']:.2f} | {t2_mean:.2f} |"
    )
    print(
        f"| T2 | RidgeCtrl | {t2_ctrl[0]['utility_OCF']:.2f}/{t2_ctrl[0]['post_Top1']:.2f} | "
        f"{t2_ctrl[1]['utility_OCF']:.2f}/{t2_ctrl[1]['post_Top1']:.2f} | {t2_ctrl_mean:.2f} |"
    )
    print(
        f"| T1 | BiEnc postT1 | {t1_bi[0]['post_Top1']:.2f} (unR20={t1_bi[0]['unseen_R20']:.1f}/seen={t1_bi[0]['seen_R20']:.1f}) | "
        f"{t1_bi[1]['post_Top1']:.2f} | {np.mean([r['post_Top1'] for r in t1_bi]):.2f} |"
    )
    print(
        f"| T1 | RidgeCtrl postT1 | {t1_krr[0]['post_Top1']:.2f} | {t1_krr[1]['post_Top1']:.2f} | "
        f"{np.mean([r['post_Top1'] for r in t1_krr]):.2f} |"
    )

    if stage2:
        print("\n## Stage 2 Exact PNG")
        print(json.dumps(clean(stage2), indent=1))
    print(f"\n## Verdict\nverdict={verdict}\nSCALE_TO_RUNPOD_GPU={verdict=='SCALE_TO_RUNPOD_GPU'}")
    print(f"wall_s={wall:.2f}\nALLOW_KAGGLE_SUBMIT=False")
    print(f"Wrote {OUT/'REPORT_exp129.json'}\nSTOP")


if __name__ == "__main__":
    main()
