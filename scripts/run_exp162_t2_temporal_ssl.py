"""EXP162 — T2 temporal-consistency SSL match term (Codex overnight).

Consult: .cache_tmp/overnight_2026-12-08_consult/answer.md

Encoder: neural_features4 → MLP 4U→512→512→128 L2-normalized.
Train 12 ep, bs 256, AdamW 1e-3, InfoNCE τ=0.10, seed 162.
Positives: distinct reps, each missing a different window (masked arm).
Control: same but unmasked windows.
Infer: all windows, mean over reps, mean over fit-day templates, cosine bank.
Replace α fraction of exp91 match@0.15: L = add_evidence(L_vt, (1-α)*match + α*ssl_scaled, 0.15)
Pragmatic form: L = L_ship + α * add_evidence(L_base, R_ssl - R_match_proxy, None) is messy.
Locked form used here:
  L_base' = add_evidence(add_evidence(l_view, l_time, 0.75), mix, 0.15)
  mix = (1-β)*match + β*row_scale(ssl) with β∈{0,.05,.10,.15}
  then EXP122B fuse. For inner without components: L_ship + β * add_evidence(Lb, R_ssl, None)
  with β grid; advance only if masked beats best unmasked at same β and clears +0.10.

Usage: FOLD=0 python scripts/run_exp162_t2_temporal_ssl.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import build, fuse_t  # noqa: E402
from siclink.exp121_core.common import MICE, RUNS, exact_png, fold_ctx, load_train  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

FOLD = int(os.environ.get("FOLD", "0"))
G = 2408
WINDOWS = ((3, 7), (7, 11), (11, 16), (16, 23))
ALPHAS = (0.0, 0.05, 0.10, 0.15)
EPOCHS, BS, LR, TAU_NCE, SEED = 12, 256, 1e-3, 0.10, 162
INNER_ADVANCE = 0.10
PASS_MEAN, PASS_FLOOR, PASS_Z = 0.30, -0.15, 2.5
TAU_ANCHOR = 0.17
CACHE = ROOT / ".cache_tmp" / "exp122b_lda_fusion" / f"f{FOLD}"
_LOCK = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())["inner_lock"]
TAU_SHIP = float(_LOCK["tau_star"])
G1, G2 = float(_LOCK["gamma_star"]), float(_LOCK["gamma2_star"])
OUT = RUNS / "exp162_t2_temporal_ssl" / f"f{FOLD}"
CONSULT = ROOT / ".cache_tmp" / "overnight_2026-12-08_consult" / "answer.md"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e162] {msg}", flush=True)


def decode(L, tau, U2):
    return (posterior(L.astype(np.float32), tau) @ U2.T).argmax(1)


def neural_features4(raw):
    """raw (G,R,U,T) → (G,R,4U) Anscombe window feats."""
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in WINDOWS], -1)  # G,R,U,4
    A = np.sqrt(counts.astype(np.float32) + 0.375)
    return A.reshape(*raw.shape[:2], -1)


def mask_window(feats, w_drop, U):
    """Zero one of 4 window blocks. feats (..., 4U)."""
    out = feats.copy()
    out[..., w_drop * U:(w_drop + 1) * U] = 0.0
    return out


class Enc(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 512), nn.GELU(),
            nn.Linear(512, 512), nn.GELU(),
            nn.Linear(512, 128),
        )

    def forward(self, x):
        z = self.net(x)
        return F.normalize(z, dim=-1)


def train_ssl(day_feats, U, masked: bool, tag: str):
    """day_feats (G,R,4U) one day. Returns encoder."""
    torch.manual_seed(SEED)
    d_in = day_feats.shape[-1]
    model = Enc(d_in).to(DEVICE)
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert nparam >= 300_000, nparam
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    R = day_feats.shape[1]
    losses = []
    for ep in range(EPOCHS):
        model.train()
        order = np.random.default_rng(SEED + ep).permutation(G)
        tot, n = 0.0, 0
        for s in range(0, G, BS):
            idx = order[s:s + BS]
            # two views: different reps, different masks if masked
            r1 = np.random.randint(0, R, size=len(idx))
            r2 = (r1 + 1 + np.random.randint(0, max(R - 1, 1), size=len(idx))) % R
            x1 = day_feats[idx, r1]
            x2 = day_feats[idx, r2]
            if masked:
                m1 = np.random.randint(0, 4, size=len(idx))
                m2 = (m1 + 1 + np.random.randint(0, 3, size=len(idx))) % 4
                for i in range(len(idx)):
                    x1[i] = mask_window(x1[i][None], int(m1[i]), U)[0]
                    x2[i] = mask_window(x2[i][None], int(m2[i]), U)[0]
            t1 = torch.from_numpy(x1).float().to(DEVICE)
            t2 = torch.from_numpy(x2).float().to(DEVICE)
            z1, z2 = model(t1), model(t2)
            logits = z1 @ z2.T / TAU_NCE
            labels = torch.arange(len(idx), device=DEVICE)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
            n += len(idx)
        losses.append(tot / max(n, 1))
        if ep == 0 or ep + 1 == EPOCHS or (ep + 1) % 4 == 0:
            log(f"  {tag} ep {ep+1}/{EPOCHS} loss={losses[-1]:.4f} params={nparam}")
    assert losses[-1] < losses[0], (losses[0], losses[-1])
    model.eval()
    return model, losses, nparam


@torch.no_grad()
def embed_bank(model, feats, U):
    """feats (G,R,4U) → (G,128) mean-over-reps embedding (all windows)."""
    model.eval()
    outs = []
    x = feats.mean(1)  # G,4U use mean rep then encode — also encode each rep and mean
    # mean of per-rep embeddings
    R = feats.shape[1]
    acc = None
    for r in range(R):
        z = []
        for s in range(0, G, BS):
            t = torch.from_numpy(feats[s:s + BS, r]).float().to(DEVICE)
            z.append(model(t).cpu().numpy())
        zr = np.concatenate(z, 0)
        acc = zr if acc is None else acc + zr
    return acc / R


def cosine_R(query_e, gallery_e):
    q = query_e / np.maximum(np.linalg.norm(query_e, axis=1, keepdims=True), 1e-8)
    g = gallery_e / np.maximum(np.linalg.norm(gallery_e, axis=1, keepdims=True), 1e-8)
    return (q @ g.T).astype(np.float32)


def main():
    assert CONSULT.exists()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    C = build()
    ids, pix, memo, U2 = C["ids"], C["pix"], C["memo"], C["U2"]
    ctx = fold_ctx(FOLD)
    sessions = [*ctx["train_sessions"], ctx["heldout_session"]]
    log(f"fold={FOLD} device={DEVICE} tau={TAU_SHIP} g1={G1} g2={G2}")

    feats = {m: [] for m in MICE}
    U_m = {}
    for m in MICE:
        for s in sessions:
            X, _ = load_train(m, s)
            f = neural_features4(X[ids])
            feats[m].append(f)
            U_m[m] = X.shape[2]
        # standardize per mouse using train days mean/std of flattened
        stack = np.concatenate([feats[m][a].reshape(-1, feats[m][a].shape[-1]) for a in range(3)], 0)
        mu, sd = stack.mean(0), np.maximum(stack.std(0), 1e-3)
        feats[m] = [((f - mu) / sd).astype(np.float32) for f in feats[m]]

    for m in MICE:
        Lship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        mism = int((decode(Lship, TAU_SHIP, U2) != np.load(CACHE / f"pred_T2_1_boosted_lda_{m}.npy")).sum())
        mism_a = int((decode(C["LB"][m], TAU_ANCHOR, U2) != np.load(CACHE / f"pred_T2_1_anchor_alpha0_{m}.npy")).sum())
        log(f"preflight {m}: shipped {mism} anchor {mism_a}")
        assert mism == 0 and mism_a == 0

    # Inner: train SSL per cell on each of 2 fit days separately? Codex: positives from one fit-day.
    # Train on concatenated fit days' groups (each glyph-day as group). Use day0 of fit for training simplicity:
    # train on both fit days pooled as separate groups (2G groups) — actually train on each fit day and average R.
    cells = {}
    for m in MICE:
        U = U_m[m]
        for v in range(3):
            fit = [a for a in range(3) if a != v]
            Rm, Ru = [], []
            for a in fit:
                model_m, loss_m, np_m = train_ssl(feats[m][a], U, masked=True, tag=f"{m}_v{v}_d{a}_mask")
                model_u, loss_u, np_u = train_ssl(feats[m][a], U, masked=False, tag=f"{m}_v{v}_d{a}_ctrl")
                # gallery from this fit day, query = held inner day
                gal_m = embed_bank(model_m, feats[m][a], U)
                gal_u = embed_bank(model_u, feats[m][a], U)
                q_m = embed_bank(model_m, feats[m][v], U)
                q_u = embed_bank(model_u, feats[m][v], U)
                Rm.append(cosine_R(q_m, gal_m))
                Ru.append(cosine_R(q_u, gal_u))
            R_mask = np.mean(Rm, 0).astype(np.float32)
            R_ctrl = np.mean(Ru, 0).astype(np.float32)
            Lship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            Lb = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            cells[(m, v)] = dict(Lship=Lship, Lb=Lb, Rm=R_mask, Rc=R_ctrl, nparam=np_m)
            log(f"inner {m} v{v}: SSL ready")

    base = {k: float(exact_png(ids[decode(c["Lship"], TAU_SHIP, U2)], ids, pix, memo).mean()) for k, c in cells.items()}

    def mean_gain(arm, alpha):
        gains = []
        for key, c in cells.items():
            if alpha == 0:
                L = c["Lship"]
            else:
                R = c["Rm"] if arm == "mask" else c["Rc"]
                L = c["Lship"] + alpha * add_evidence(c["Lb"], R, None)
            s = float(exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo).mean())
            gains.append(s - base[key])
        return float(np.mean(gains))

    inner_m = {a: mean_gain("mask", a) for a in ALPHAS}
    inner_c = {a: mean_gain("ctrl", a) for a in ALPHAS}
    for a in ALPHAS:
        log(f"alpha={a}: mask {inner_m[a]:+.4f} ctrl {inner_c[a]:+.4f}")

    alpha_star = max(ALPHAS, key=lambda a: (round(inner_m[a], 9), -a))
    advance = bool(
        alpha_star > 0
        and inner_m[alpha_star] >= INNER_ADVANCE
        and (inner_m[alpha_star] - inner_c[alpha_star]) >= 0.05
    )
    lock = {
        "fold": FOLD, "alpha_star": alpha_star,
        "inner_mask": {str(a): inner_m[a] for a in ALPHAS},
        "inner_ctrl": {str(a): inner_c[a] for a in ALPHAS},
        "advance": advance, "lock": {"tau": TAU_SHIP, "g1": G1, "g2": G2},
        "consult": str(CONSULT), "ALLOW_KAGGLE_SUBMIT": False,
        "nparam": cells[("mice1", 0)]["nparam"],
    }
    (OUT / "SELECTION_LOCK.json").write_text(json.dumps(lock, indent=2, default=float))
    report = dict(lock)
    if not advance:
        report["verdict"] = "KILL_INNER_NO_ADVANCE"
        report["wall_s"] = time.time() - t0
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        log(f"stop alpha*={alpha_star} mask={inner_m[alpha_star]:+.4f}")
        return report

    # Outer: train on each of 3 days, average R
    per, sel_s, ship_s = {}, [], []
    for m in MICE:
        U = U_m[m]
        Rs = []
        for a in range(3):
            model_m, _, _ = train_ssl(feats[m][a], U, masked=True, tag=f"outer_{m}_d{a}")
            gal = embed_bank(model_m, feats[m][a], U)
            q = embed_bank(model_m, feats[m][3], U)
            Rs.append(cosine_R(q, gal))
        R = np.mean(Rs, 0).astype(np.float32)
        Lship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        L = Lship + alpha_star * add_evidence(C["LB"][m].astype(np.float32), R, None)
        s_ship = exact_png(ids[decode(Lship, TAU_SHIP, U2)], ids, pix, memo)
        s_sel = exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo)
        per[m] = dict(ocf_ship=float(s_ship.mean()), ocf_sel=float(s_sel.mean()), gain=float((s_sel - s_ship).mean()))
        sel_s.append(np.asarray(s_sel, np.float64))
        ship_s.append(np.asarray(s_ship, np.float64))
        log(f"outer {m}: {per[m]}")
    gains = [per[m]["gain"] for m in MICE]
    mean_gain_o = float(np.mean(gains))
    zstat = paired_sample_bootstrap_z(np.concatenate(sel_s), np.concatenate(ship_s))
    passed = bool(mean_gain_o >= PASS_MEAN and min(gains) >= PASS_FLOOR and zstat["z"] >= PASS_Z)
    report.update(outer=dict(alpha=alpha_star, per_mouse=per, mean_gain=mean_gain_o, paired_bootstrap=zstat),
                  verdict="PASS_TO_FOLD1" if passed else "KILL_OUTER", wall_s=time.time() - t0)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(json.dumps({"verdict": report["verdict"], "mean_gain": mean_gain_o, "z": zstat["z"]}, default=float))
    return report


if __name__ == "__main__":
    main()
