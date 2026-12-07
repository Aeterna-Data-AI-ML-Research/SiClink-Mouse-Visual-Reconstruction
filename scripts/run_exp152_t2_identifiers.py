"""EXP152 — T2 identifiers: contrastive retrieval (T2-A) and RBF kernel ridge (T2-B), fold 0.

Consult: .cache_tmp/exp152_consult/answer.md (Astra medium). Stages, per technique:
  INNER  (decisions locked here): per mouse and inner day v, fit identifier on the other two source days,
         score day v. Fuse L = L_shipped + alpha * add_evidence(L_base_inner, R, None) at tau 0.24.
         One shared alpha in {0, 0.1, 0.25, 0.5} chosen by six-cell mean paired exact PNG gain over alpha 0.
         Ties -> smaller alpha. alpha 0 wins -> KILL, no outer read.
  OUTER  (only if alpha* > 0): preflight (alpha 0 reproduces shipped 0.24 and anchor 0.17 predictions with 0
         mismatches), refit on all three source days, score held-out day once with alpha*.
         PASS only if fold mean gain >= +0.30 and each mouse >= -0.15.

Usage: FOLD=0 python scripts/run_exp152_t2_identifiers.py [A|B]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("FOLD", "0")
from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import build, fuse_t  # noqa: E402
from siclink.exp121_core.common import MICE, RUNS, exact_png  # noqa: E402

FOLD = int(os.environ.get("FOLD", "0"))
G = 2408
TAU_SHIP, TAU_ANCHOR = 0.24, 0.17
G1, G2 = 0.35, 0.50
ALPHAS = (0.0, 0.1, 0.25, 0.5)
PASS_MEAN, PASS_FLOOR = 0.30, -0.15
SEED = 152
OUT_ROOT = RUNS / "exp152_t2_identifiers" / f"f{FOLD}"
CACHE_B = ROOT / f".cache_tmp/exp122b_lda_fusion/f{FOLD}"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e152] {msg}", flush=True)


def ink_features(pix, ids):
    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = 16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
    return ink.astype(np.float32)


def standardize(feats_list):
    Xtr = np.concatenate(feats_list)
    mu = Xtr.mean(0)
    sd = np.maximum(Xtr.std(0), 1e-3)
    return [((f - mu) / sd).astype(np.float32) for f in feats_list], mu, sd


# ---------- T2-A contrastive dual tower ----------
def train_contrastive(day_feats, ink, seed):
    """day_feats: list of standardized (G, F) arrays for the fit days. Returns (f, g) towers."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Fdim = day_feats[0].shape[1]
    f = nn.Sequential(nn.Linear(Fdim, 640), nn.GELU(), nn.Linear(640, 160))
    g = nn.Sequential(nn.Linear(ink.shape[1], 640), nn.GELU(), nn.Linear(640, 160))
    opt = torch.optim.AdamW(list(f.parameters()) + list(g.parameters()), lr=3e-4, weight_decay=1e-2)
    X = [torch.from_numpy(x) for x in day_feats]
    I = torch.from_numpy(ink)
    days = len(X)
    pairs = [(q, t) for q in range(days) for t in range(days) if q != t]
    losses = []
    for epoch in range(30):
        total = 0.0
        count = 0
        for qd, td in pairs:
            order = rng.permutation(G)
            for start in range(0, G, 128):
                idx = torch.from_numpy(order[start:start + 128])
                gal = F.normalize(F.normalize(f(X[td]), dim=1) + F.normalize(g(I), dim=1), dim=1)  # (G,160)
                q = F.normalize(f(X[qd][idx]), dim=1)
                logits = q @ gal.T / 0.07
                loss = F.cross_entropy(logits, idx)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
                count += len(idx)
        losses.append(total / count)
    return f.eval(), g.eval(), losses


def score_contrastive(f, g, fit_days, query, ink):
    with torch.no_grad():
        I = torch.from_numpy(ink)
        protos = torch.stack([F.normalize(f(torch.from_numpy(x)), dim=1) for x in fit_days]).mean(0)
        gal = F.normalize(F.normalize(protos, dim=1) + F.normalize(g(I), dim=1), dim=1)
        q = F.normalize(f(torch.from_numpy(query)), dim=1)
        return (q @ gal.T).numpy().astype(np.float32)


# ---------- T2-B RBF kernel ridge ----------
def sqdist(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0)


def rbf_scores(fit_days, query):
    Z = np.concatenate(fit_days).astype(np.float64)
    Y = np.tile(np.eye(G, dtype=np.float64), (len(fit_days), 1))
    S = sqdist(Z, Z)
    off = S[~np.eye(len(Z), dtype=bool)]
    m = float(np.median(off))
    K = np.exp(-S / m)
    W = np.linalg.solve(K + 0.1 * np.eye(len(Z)), Y)
    Kq = np.exp(-sqdist(query.astype(np.float64), Z) / m)
    return (Kq @ W).astype(np.float32)


def knn_scores(fit_days, query):
    """T2-D cosine 1-NN per glyph: max over fit days of cosine(query, that day's glyph row)."""
    q = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-8)
    out = None
    for d in fit_days:
        dn = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8)
        S = q @ dn.T
        out = S if out is None else np.maximum(out, S)
    return out.astype(np.float32)


def cca_scores(fit_days, query, ink, k=32, reg=1e-2):
    """T2-E CCA between standardized neural features and glyph ink (k=32 fixed, reg=1e-2 fixed)."""
    Xs = np.concatenate(fit_days).astype(np.float64)
    Ys = np.concatenate([ink] * len(fit_days)).astype(np.float64)
    mx, my = Xs.mean(0), Ys.mean(0)
    Xc, Yc = Xs - mx, Ys - my
    n = len(Xc)
    Cxx = Xc.T @ Xc / n + reg * np.eye(Xc.shape[1])
    Cyy = Yc.T @ Yc / n + reg * np.eye(Yc.shape[1])
    Cxy = Xc.T @ Yc / n

    def inv_sqrt(C):
        w, V = np.linalg.eigh(C)
        return (V / np.sqrt(np.maximum(w, 1e-10))) @ V.T
    Wx, Wy = inv_sqrt(Cxx), inv_sqrt(Cyy)
    U, _, Vt = np.linalg.svd(Wx @ Cxy @ Wy, full_matrices=False)
    A = Wx @ U[:, :k]
    B = Wy @ Vt[:k].T
    xq = (query.astype(np.float64) - mx) @ A
    yg = (ink.astype(np.float64) - my) @ B
    xq /= np.maximum(np.linalg.norm(xq, axis=1, keepdims=True), 1e-8)
    yg /= np.maximum(np.linalg.norm(yg, axis=1, keepdims=True), 1e-8)
    return (xq @ yg.T).astype(np.float32)


def identifier_scores(tech, fit_days, query, ink):
    if tech == "A":
        f, g, losses = train_contrastive(fit_days, ink, SEED)
        return score_contrastive(f, g, fit_days, query, ink), losses
    if tech == "D":
        return knn_scores(fit_days, query), None
    if tech == "E":
        return cca_scores(fit_days, query, ink), None
    return rbf_scores(fit_days, query), None


def run(tech):
    t0 = time.time()
    torch.set_num_threads(4)
    C = build()
    ink = ink_features(C["pix"], C["ids"])
    OUT = OUT_ROOT / tech
    OUT.mkdir(parents=True, exist_ok=True)
    rep_b = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())
    assert abs(rep_b["inner_lock"]["tau_star"] - TAU_SHIP) < 1e-9
    report = {"technique": tech, "fold": FOLD, "inner": {}, "outer": {}}
    ids, pix, memo, U2 = C["ids"], C["pix"], C["memo"], C["U2"]
    cell_R, cell_ocf, changes, top1 = {}, {}, {}, {}
    # ---- INNER (locked here)
    for m in MICE:
        D = C["D"][m]
        for v in range(3):
            fit = [a for a in range(3) if a != v]
            fit_feats, mu_sd_src = [D[a] for a in fit], None
            std, mu, sd = standardize([D[a] for a in fit])
            query = ((D[v] - mu) / sd).astype(np.float32)
            R, losses = identifier_scores(tech, std, query, ink)
            cell_R[(m, v)] = R
            top1[f"{m}_v{v}"] = float((R.argmax(1) == np.arange(G)).mean() * 100)
            if losses is not None:
                log(f"inner {m} v{v}: contrastive losses {[round(x, 3) for x in losses[-3:]]}")
            log(f"inner {m} v{v}: standalone top1 {top1[f'{m}_v{v}']:.2f}")
    for m in MICE:
        for v in range(3):
            Lb = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            Lship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            for alpha in ALPHAS:
                L = Lship if alpha == 0 else Lship + alpha * add_evidence(Lb, cell_R[(m, v)], None)
                pred = (posterior(L.astype(np.float32), TAU_SHIP) @ U2.T).argmax(1)
                cell_ocf[(alpha, m, v)] = float(exact_png(ids[pred], ids, pix, memo).mean())
                if alpha > 0:
                    changes[(alpha, m, v)] = int((pred != (posterior(Lship.astype(np.float32), TAU_SHIP) @ U2.T).argmax(1)).sum())
            log(f"inner {m} v{v}: alpha0 {cell_ocf[(0.0, m, v)]:.3f}; "
                f"alpha0.25 {cell_ocf[(0.25, m, v)]:.3f}")
    gains = {a: float(np.mean([cell_ocf[(a, m, v)] - cell_ocf[(0.0, m, v)] for m in MICE for v in range(3)])) for a in ALPHAS}
    best = max(ALPHAS, key=lambda a: (round(gains[a], 9), -a))
    report["inner"] = dict(top1=top1, mean_gain_over_alpha0={str(a): gains[a] for a in ALPHAS}, alpha_star=best,
                           cell_ocf={f"a{a}_{m}_v{v}": cell_ocf[(a, m, v)] for a in ALPHAS for m in MICE for v in range(3)},
                           changed_predictions={f"a{a}_{m}_v{v}": changes[(a, m, v)] for a in ALPHAS[1:] for m in MICE for v in range(3)})
    log(f"{tech} inner mean gain by alpha {gains}; alpha*={best}")
    if best == 0.0:
        report["verdict"] = "KILL_INNER_ALPHA0"
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        log("alpha*=0 -> stop before outer day")
        return

    # ---- OUTER (only if alpha* > 0)
    outer_R, outer_ship = {}, {}
    for m in MICE:
        D = C["D"][m]
        std, mu, sd = standardize([D[a] for a in range(3)])
        query = ((D[3] - mu) / sd).astype(np.float32)
        outer_R[m], _ = identifier_scores(tech, std, query, ink)
        L_ship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        pred0 = (posterior(L_ship, TAU_SHIP) @ U2.T).argmax(1)
        ref = np.load(CACHE_B / f"pred_T2_1_boosted_lda_{m}.npy")
        assert int((pred0 != ref).sum()) == 0, f"outer shipped preflight failed {m}"
        pa = (posterior(C["LB"][m].astype(np.float32), TAU_ANCHOR) @ U2.T).argmax(1)
        assert int((pa != np.load(CACHE_B / f"pred_T2_1_anchor_alpha0_{m}.npy")).sum()) == 0, f"anchor preflight failed {m}"
        outer_ship[m] = pred0
        log(f"{m}: outer preflights OK")
    per, gains_m = {}, []
    for m in MICE:
        L = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2) + best * add_evidence(C["LB"][m], outer_R[m], None)
        pred = (posterior(L.astype(np.float32), TAU_SHIP) @ U2.T).argmax(1)
        s_ship = exact_png(ids[outer_ship[m]], ids, pix, memo)
        s_cand = exact_png(ids[pred], ids, pix, memo)
        g = float((s_cand - s_ship).mean())
        gains_m.append(g)
        per[m] = dict(ocf_ship=float(s_ship.mean()), ocf_cand=float(s_cand.mean()), gain=g,
                      pred_changes=int((pred != outer_ship[m]).sum()), top1=float((outer_R[m].argmax(1) == np.arange(G)).mean() * 100))
        log(f"outer {m}: shipped {s_ship.mean():.4f} candidate {s_cand.mean():.4f} gain {g:+.4f}")
    mean_gain = float(np.mean(gains_m))
    passed = bool(mean_gain >= PASS_MEAN and min(gains_m) >= PASS_FLOOR)
    report["outer"] = dict(alpha=best, per_mouse=per, mean_gain=mean_gain, floor_ok=bool(min(gains_m) >= PASS_FLOOR))
    report["verdict"] = "PASS_TO_FOLD1" if passed else "KILL_OUTER"
    report["wall_s"] = time.time() - t0
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(json.dumps({"tech": tech, "alpha": best, "mean_gain": mean_gain, "verdict": report["verdict"]}, default=float))


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "A")
