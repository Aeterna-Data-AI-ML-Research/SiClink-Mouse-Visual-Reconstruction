"""EXP157 — T2 next three, fold 0, locked protocol (inner LODO selection, one outer read).

Modes (FOLD=0 only): python scripts/run_exp157_t2_next_three.py {twin|timing|gate}

  twin    (a) forward-twin synthetic pairs. Per mouse and inner cell, train a ForwardV1Real twin on the
              fit days (glyph 13-channel image -> 25-bin Anscombe counts per unit, mean over reps).
              A synthetic day = twin prediction + a residual drawn from the fit residuals (glyph
              permutation, random fit day). k synthetic days are appended to the fit days of the
              PCA-whitened shrinkage-Gaussian identifier (EXP155 engine). k in {0,1,2}; k=0 is the
              real-only identifier on the same features (the baseline for this mode).
  timing  (c) per-unit first-spike bin (10 ms bins, mean over reps) and burst fraction (share of spikes
              in ISI<4 ms pairs, from the raw B array). Same whitened Gaussian identifier.
  gate    (b) uncertainty-gated injection of the EXP155 identifier (EXP151 features). Gate
              g_i = sigmoid(a + b * z_i), z_i = standardized posterior entropy of the shipped L
              (statistics pooled over inner cells, applied unchanged to the outer day), plus an
              ungated baseline.

Decode (all modes): L = L_ship + alpha * g * add_evidence(L_base, R, None);
pred = argmax of posterior(L, tau_ship) @ U2.T. Inner selects one setting by mean paired exact PNG gain
over the shipped decode across six mouse-day cells. Outer (one read, only if the selected gain > 0):
preflight, then the held-out day. PASS = mean >= +0.30, each mouse >= -0.15, paired z >= 2.5.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")

from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import build, fuse_t  # noqa: E402
from scripts.run_exp155_t2_whitened_gauss import whitened_gauss_scores  # noqa: E402
from siclink.exp121_core.common import MICE, RUNS, exact_png, fold_ctx, load_train  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

FOLD = int(os.environ.get("FOLD", "0"))
G = 2408
TAU_ANCHOR = 0.17
ALPHAS = (0.1, 0.25, 0.5)
GATE_AB = ((-1.0, 1.0), (-1.0, 2.0), (0.0, 1.0), (0.0, 2.0), (1.0, 1.0), (1.0, 2.0))
GATE_ALPHAS = (0.25, 0.5, 1.0)
K_SYN = (0, 1, 2)
TWIN_EPOCHS = 40
SEED = 157
PASS_MEAN, PASS_FLOOR, PASS_Z = 0.30, -0.15, 2.5
CACHE = ROOT / ".cache_tmp" / "exp122b_lda_fusion" / f"f{FOLD}"
_LOCK = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())["inner_lock"]
TAU_SHIP, G1, G2 = float(_LOCK["tau_star"]), float(_LOCK["gamma_star"]), float(_LOCK["gamma2_star"])


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e157] {msg}", flush=True)


def decode(L, tau, U2):
    return (posterior(L.astype(np.float32), tau) @ U2.T).argmax(1)


# ---------------- features ----------------
def anscombe_mean(X):
    """X (G, R, U, T) counts -> (G, U, T): Anscombe per rep, mean over reps."""
    return (2.0 * np.sqrt(X.astype(np.float32) + 0.375)).mean(1)


def timing_feats(X, B):
    """X (G,R,U,T) counts per bin, B (G,R,U) ISI<4 ms pairs -> (G, 2U) = [first-spike bin, burst fraction]."""
    T = X.shape[-1]
    has = X > 0
    first = np.where(has.any(-1), has.argmax(-1), T).astype(np.float32)
    lat = first.mean(1)
    cnt = X.sum(-1).astype(np.float32)
    burst = (B.astype(np.float32) / np.maximum(cnt, 1.0)).mean(1)
    return np.concatenate([lat, burst], 1).astype(np.float32)


def gate_weight(z, a, b):
    return 1.0 / (1.0 + np.exp(-(a + b * z)))


def entropy_rows(P):
    return -(P * np.log(np.maximum(P, 1e-12))).sum(1)


# ---------------- forward twin ----------------
def train_twin(Y_days, g13, seed):
    """Y_days (G, D, U, T) Anscombe targets, g13 (G,13,64,64) float16. Returns pred (G,D,U,T), rng."""
    from scripts.solo_real_forward_v1 import DEVICE, ForwardV1Real

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    _, D, U, T = Y_days.shape
    mu = Y_days.mean((0, 1), keepdims=True)
    sd = Y_days.std((0, 1), keepdims=True) + 1e-6
    Yn = torch.from_numpy(((Y_days - mu) / sd).astype(np.float32))
    Xg = torch.from_numpy(g13)
    model = ForwardV1Real(n_units=U, n_sess=D, t_bins=T).to(DEVICE)
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert nparam >= 300_000, nparam
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TWIN_EPOCHS)
    bs = 64
    losses = []
    for ep in range(TWIN_EPOCHS):
        model.train()
        order = torch.randperm(G)
        tot, n = 0.0, 0
        for s in range(0, G, bs):
            idx = order[s:s + bs]
            xb = Xg[idx].float().to(DEVICE)
            yb = Yn[idx].to(DEVICE)
            h = model.encode_base(xb)
            loss = 0.0
            for d in range(D):
                sess = torch.full((len(idx),), d, device=DEVICE, dtype=torch.long)
                loss = loss + torch.nn.functional.mse_loss(model.apply_session(h, sess), yb[:, d])
            loss = loss / D
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
            n += len(idx)
        sched.step()
        losses.append(tot / n)
    assert losses[-1] < losses[0], (losses[0], losses[-1])
    model.eval()
    with torch.no_grad():
        h_all = torch.cat([model.encode_base(Xg[s:s + bs].float().to(DEVICE)) for s in range(0, G, bs)], 0)
        preds = [model.apply_session(h_all, torch.full((G,), d, device=DEVICE, dtype=torch.long)).cpu().numpy()
                 for d in range(D)]
    pred = (np.stack(preds, 1) * sd + mu).astype(np.float32)
    log(f"    twin: params={nparam} loss {losses[0]:.4f}->{losses[-1]:.4f} (D={D} days)")
    return pred, rng


def synthetic_days(Y_days, pred, k, rng):
    """k synthetic (G, U*T) days: twin mean + residual from a random fit day, glyph-permuted."""
    resid = Y_days - pred
    pmean = pred.mean(1)
    out = []
    for _ in range(k):
        perm = rng.permutation(G)
        day = rng.integers(0, Y_days.shape[1], size=G)
        out.append((pmean + resid[perm, day]).reshape(G, -1))
    return out


# ---------------- main ----------------
def main(mode):
    assert mode in ("twin", "timing", "gate"), mode
    t0 = time.time()
    C = build()
    ids, pix, memo, U2 = C["ids"], C["pix"], C["memo"], C["U2"]
    ctx = fold_ctx(FOLD)
    sessions = [*ctx["train_sessions"], ctx["heldout_session"]]
    raw = {m: [] for m in MICE}
    for m in MICE:
        for s in sessions:
            X, B = load_train(m, s)
            raw[m].append((X[ids], B[ids]))
    OUT = RUNS / "exp157_t2_next_three" / mode / f"f{FOLD}"
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"mode={mode} fold={FOLD} lock tau={TAU_SHIP} g1={G1} g2={G2}")

    g13 = None
    if mode == "twin":
        from scripts.solo_real_forward_v1 import DEVICE, build_glyph13
        g13 = build_glyph13(np.asarray(pix[ids]), DEVICE)
        log(f"glyph13 {g13.shape}")

    # ---- preflight (no OCF scoring)
    for m in MICE:
        Lship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        ref = np.load(CACHE / f"pred_T2_1_boosted_lda_{m}.npy")
        ref_a = np.load(CACHE / f"pred_T2_1_anchor_alpha0_{m}.npy")
        mism = int((decode(Lship, TAU_SHIP, U2) != ref).sum())
        mism_a = int((decode(C["LB"][m], TAU_ANCHOR, U2) != ref_a).sum())
        log(f"preflight {m}: shipped mismatches {mism}, anchor mismatches {mism_a}")
        assert mism == 0 and mism_a == 0, f"preflight failed {m}"

    def identifiers(m, fit_idx, q_idx):
        """Returns dict variant -> (G,G) identifier log-likelihood matrix for query day q_idx."""
        if mode == "gate":
            D = C["D"][m]
            return {"w": whitened_gauss_scores([D[a] for a in fit_idx], D[q_idx])}
        if mode == "timing":
            F = {a: timing_feats(raw[m][a][0], raw[m][a][1]) for a in fit_idx + [q_idx]}
            return {"timing": whitened_gauss_scores([F[a] for a in fit_idx], F[q_idx])}
        Y = {a: anscombe_mean(raw[m][a][0]) for a in fit_idx + [q_idx]}
        Y_days = np.stack([Y[a] for a in fit_idx], 1)
        pred, rng = train_twin(Y_days, g13, SEED)
        out = {}
        for k in K_SYN:
            syn = synthetic_days(Y_days, pred, k, rng)
            fit_flat = [Y[a].reshape(G, -1) for a in fit_idx] + syn
            out[f"k{k}"] = whitened_gauss_scores(fit_flat, Y[q_idx].reshape(G, -1))
        return out

    # ---- INNER (selection only): six mouse-day cells
    cells = {}
    H_all = []
    for m in MICE:
        for v in range(3):
            fit = [a for a in range(3) if a != v]
            Lship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            Lb = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            Hs = entropy_rows(posterior(Lship, TAU_SHIP))
            H_all.append(Hs)
            R = identifiers(m, fit, v)
            cells[(m, v)] = dict(Lship=Lship, Lb=Lb, H=Hs, R=R)
            log(f"inner {m} v{v}: identifiers {sorted(R)}")
    Hall = np.concatenate(H_all)
    h_mu, h_sd = float(Hall.mean()), float(Hall.std() + 1e-8)

    if mode == "twin":
        settings = [(f"k{k}", a, None) for k in K_SYN for a in ALPHAS]
    elif mode == "timing":
        settings = [("timing", a, None) for a in ALPHAS]
    else:
        settings = [("w", a, None) for a in ALPHAS] + [("w", ga, ab) for ab in GATE_AB for ga in GATE_ALPHAS]

    def build_L(Lship, Lb, H, R, a, ab):
        scaled = add_evidence(Lb, R, None)
        g = np.ones(R.shape[0], np.float32)
        if ab is not None:
            g = gate_weight((H - h_mu) / h_sd, ab[0], ab[1]).astype(np.float32)
        return Lship + a * g[:, None] * scaled

    base = {}
    for key, c in cells.items():
        base[key] = float(exact_png(ids[decode(c["Lship"], TAU_SHIP, U2)], ids, pix, memo).mean())

    inner = {}
    for var, a, ab in settings:
        gains = []
        for key, c in cells.items():
            L = build_L(c["Lship"], c["Lb"], c["H"], c["R"][var], a, ab)
            s = float(exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo).mean())
            gains.append(s - base[key])
        name = f"{var}|alpha={a}|gate={ab}"
        inner[name] = float(np.mean(gains))
        log(f"setting {name}: mean inner gain {inner[name]:+.4f}")

    best_name = max(inner, key=lambda k: round(inner[k], 9))
    best_gain = inner[best_name]
    best = next(s for s in settings if f"{s[0]}|alpha={s[1]}|gate={s[2]}" == best_name)
    report = {"mode": mode, "fold": FOLD, "ALLOW_KAGGLE_SUBMIT": False, "inner_mean_gain": inner,
              "H_stats": {"mean": h_mu, "std": h_sd}, "selected": best_name, "selected_gain": best_gain}
    if best_gain <= 0.0:
        report["verdict"] = "KILL_INNER_SHIPPED_BEST"
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        log(f"best {best_name} gain {best_gain:+.4f} <= 0 -> stop before outer day")
        return report

    # ---- OUTER (one read)
    var, a, ab = best
    per, sel_s, ship_s = {}, [], []
    for m in MICE:
        Lship_o = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        Lb_o = C["LB"][m].astype(np.float32)
        Ho = entropy_rows(posterior(Lship_o, TAU_SHIP))
        R_o = identifiers(m, [0, 1, 2], 3)[var]
        L = build_L(Lship_o, Lb_o, Ho, R_o, a, ab)
        s_ship = exact_png(ids[decode(Lship_o, TAU_SHIP, U2)], ids, pix, memo)
        s_sel = exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo)
        per[m] = dict(ocf_ship=float(s_ship.mean()), ocf_sel=float(s_sel.mean()), gain=float((s_sel - s_ship).mean()))
        sel_s.append(np.asarray(s_sel, np.float64))
        ship_s.append(np.asarray(s_ship, np.float64))
        log(f"outer {m}: shipped {s_ship.mean():.4f} selected {s_sel.mean():.4f} gain {per[m]['gain']:+.4f}")
    gains = [per[m]["gain"] for m in MICE]
    mean_gain = float(np.mean(gains))
    zstat = paired_sample_bootstrap_z(np.concatenate(sel_s), np.concatenate(ship_s))
    passed = bool(mean_gain >= PASS_MEAN and min(gains) >= PASS_FLOOR and zstat["z"] >= PASS_Z)
    report.update(outer=dict(setting=best_name, per_mouse=per, mean_gain=mean_gain, paired_bootstrap=zstat),
                  verdict="PASS_TO_FOLD1" if passed else "KILL_OUTER", wall_s=time.time() - t0)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(json.dumps({"verdict": report["verdict"], "setting": best_name, "mean_gain": mean_gain,
                    "z": zstat["z"]}, default=float))
    return report


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "timing")
