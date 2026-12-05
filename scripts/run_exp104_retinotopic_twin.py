#!/usr/bin/env python3
"""EXP104_RETINOTOPIC_V1_TWIN_FEV — standalone Gaussian-RF twin vs exp74 RBF-KRR FEV gate."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from scripts.exp32_expected_ocf import posterior
from siclink.exp28_krr_assign.features import WINDOWS
from scripts.exp50_temporal_filters import time_bank
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp104_retinotopic_twin.features import build_F_img
from siclink.exp104_retinotopic_twin.model import CenterSurroundGaussianRF, sta_init_xy
from siclink.exp104_retinotopic_twin.score import fit_cov_weights, score_mix, score_precision

OUT = ROOT / "runs/exp104_retinotopic_twin"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp104_retinotopic_twin"
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
N_WIN = len(WINDOWS)  # 6
assert N_WIN == 6


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e104] {msg}", flush=True)


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def corr_col(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    out = np.zeros(a.shape[1], np.float64)
    m = den > 1e-12
    out[m] = (a[:, m] * b[:, m]).sum(0) / den[m]
    return out


def hybrid(L, ids, util, S, tau=0.17):
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred = ids[(P @ util.T).argmax(1)]
    return float(S[pred, ids].mean()), pred


def topk(L, yloc):
    order = np.argsort(-L, 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R100_pct": float((order[:, :100] == yloc[:, None]).any(1).mean() * 100),
    }


def extract_Y_UT(raw_days: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """raw_days: list of (G,R,U,25) → Y_mean (G,U,T), Y_reps for reliability from day0."""
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in raw_days]
    regs = []
    for x, p in zip(raw_days, profiles):
        reg, _ = time_bank(x, p)  # G,R,U*T
        G, R, D = reg.shape
        U = x.shape[2]
        assert D == U * N_WIN, (D, U, N_WIN)
        regs.append(reg.reshape(G, R, U, N_WIN))
    # pool sessions: mean over days of per-glyph 4-rep mean
    Y = np.mean([r.mean(1) for r in regs], 0)  # G,U,T
    return Y.astype(np.float32), regs[0].astype(np.float32)  # day0 reps for r2v2


def krr_predict(Y: np.ndarray, K: np.ndarray, lam: float, tr: np.ndarray, va: np.ndarray) -> np.ndarray:
    """Y (G,D); predict va from tr via RBF-KRR."""
    Ytr = Y[tr]
    mu = Ytr.mean(0)
    Ktr = K[np.ix_(tr, tr)]
    Kvt = K[np.ix_(va, tr)]
    alpha = np.linalg.solve(Ktr + lam * np.eye(len(tr)), Ytr - mu)
    return (Kvt @ alpha + mu).astype(np.float32)


def fev_metrics(y_hat, y_true, r2, active):
    rho4 = np.where(r2 > -0.999, 2 * r2 / (1 + r2), 0.0)
    r = corr_col(y_hat, y_true)
    fev = np.zeros_like(r)
    fev[active] = (r[active] ** 2) / np.maximum(rho4[active], 1e-8)
    w = np.where(active, np.maximum(rho4, 0), 0.0)
    w = w / max(w.sum(), 1e-12)
    return float(np.median(fev[active])), float((fev * w).sum()), r


def train_twin(
    F_img: np.ndarray,
    Y: np.ndarray,
    tr_idx: np.ndarray,
    device: torch.device,
    epochs: int = 60,
    seed: int = 0,
    ink32: np.ndarray | None = None,
) -> CenterSurroundGaussianRF:
    """Train on tr_idx; early-stop on inner 10% of tr_idx."""
    rng = np.random.default_rng(seed)
    inner = rng.permutation(tr_idx)
    n_val = max(64, int(0.10 * len(tr_idx)))
    va_inner, tr_inner = inner[:n_val], inner[n_val:]
    assert set(tr_inner).isdisjoint(set(va_inner))

    U, T = Y.shape[1], Y.shape[2]
    C = F_img.shape[1]
    model = CenterSurroundGaussianRF(U, C, n_windows=T, rank=4).to(device)
    if ink32 is None:
        ink32 = F_img.mean(1)  # crude
    xy = sta_init_xy(Y, ink32, tr_inner)
    model.init_sta(xy)
    n_p = model.n_params()
    # mice1 ~70–210k; mice2 (U=78) can be ~40k — still a real RF twin, not a linear proxy
    assert 30_000 <= n_p <= 300_000, n_p
    log(f"twin params={n_p} U={U} C={C} T={T}")

    # standardize Y on tr_inner
    mu = Y[tr_inner].mean(0)
    sd = np.maximum(Y[tr_inner].std(0), 1e-3)
    Yn = ((Y - mu) / sd).astype(np.float32)
    # channel reliability weights from split if possible — use var
    w_ch = (sd / sd.mean()).astype(np.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_state, best_score = None, -1e9
    F_t = torch.from_numpy(F_img).to(device)
    Y_t = torch.from_numpy(Yn).to(device)
    w_t = torch.from_numpy(w_ch).to(device)

    for ep in range(epochs):
        model.train()
        order = rng.permutation(tr_inner)
        total = 0.0
        for i0 in range(0, len(order), 256):
            ix = order[i0 : i0 + 256]
            xb = F_t[ix]
            yb = Y_t[ix]
            pred = model(xb)
            # Huber
            err = F.huber_loss(pred, yb, reduction="none", delta=1.0)
            loss_mse = (err * w_t[None]).mean()
            # corr loss across batch glyphs per channel
            pc = pred.reshape(len(ix), -1)
            yc = yb.reshape(len(ix), -1)
            pc = pc - pc.mean(0, keepdim=True)
            yc = yc - yc.mean(0, keepdim=True)
            corr = (pc * yc).sum(0) / (pc.norm(dim=0) * yc.norm(dim=0) + 1e-6)
            loss_corr = 1.0 - corr.mean()
            loss_l1 = 1e-4 * model.w.abs().mean()
            loss = loss_mse + 0.5 * loss_corr + loss_l1
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ix)
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(F_t[va_inner]).reshape(n_val, -1).cpu().numpy()
            yv = Yn[va_inner].reshape(n_val, -1)
            # mean channel corr
            score = float(np.nanmean(corr_col(pv, yv)))
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 10 == 0 or ep == 0:
            log(f"  ep{ep+1}/{epochs} loss={total/len(tr_inner):.4f} inner_corr={score:.4f} best={best_score:.4f}")
    model.load_state_dict(best_state)
    model.mu_ = mu
    model.sd_ = sd
    return model


@torch.no_grad()
def predict_Y(model, F_img, device):
    model.eval()
    outs = []
    Ft = torch.from_numpy(F_img).to(device)
    for i0 in range(0, len(F_img), 512):
        outs.append(model(Ft[i0 : i0 + 512]).cpu().numpy())
    Yn = np.concatenate(outs, 0)
    return Yn * model.sd_ + model.mu_


def main():
    t_all = time.time()
    report = dict(experiment="EXP104_RETINOTOPIC_V1_TWIN_FEV", ALLOW_KAGGLE_SUBMIT=False)

    # ── Pre-run code print ──
    print("=== PRE-RUN CODE PRINT ===", flush=True)
    print_snip(ROOT / "scripts/exp32_latency.py", "def align(", 18, "exp74 WINDOWS/align → (U,T)")
    print_snip(ROOT / "scripts/exp50_temporal_filters.py", "def score_time(", 16, "score_time")
    print_snip(ROOT / "siclink/exp104_retinotopic_twin/model.py", "def forward(", 28, "CenterSurroundGaussianRF.forward")
    print_snip(ROOT / "siclink/exp104_retinotopic_twin/score.py", "def score_precision(", 22, "standalone Σ⁻¹ scorer")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    # session indices: train s1..s3 → 0,1,2 ; heldout s4 → 3
    train_sessions = [0, 1, 2]
    heldout_session = 3
    assert heldout_session == 3 and 3 not in train_sessions
    t3_tr_reps, t3_val_rep = {0, 1, 2}, 3
    assert t3_tr_reps == {0, 1, 2} and t3_val_rep == 3

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    crisp = ((img[ids] >= 128) * 1.0).astype(np.float32)

    # glyph split 80/20
    rng = np.random.default_rng(104)
    perm = rng.permutation(2408)
    fev_val_idx = perm[:482]
    fev_tr_idx = perm[482:]
    assert len(fev_tr_idx) == 1926 and len(fev_val_idx) == 482
    assert set(fev_tr_idx).isdisjoint(set(fev_val_idx))
    log(f"leak gate: fev_tr∩fev_val=∅ (|tr|={len(fev_tr_idx)}, |val|={len(fev_val_idx)})")

    # load raw
    raw_path = ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz"
    assert raw_path.exists(), raw_path
    zraw = np.load(raw_path)
    raw = {m: [zraw[f"{m}_s{i}"] for i in range(4)] for m in MICE}

    ker = {
        k: np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)[k]
        for k in ("K_tt", "K_ct", "K_inv", "lam", "HA", "HB")
    }
    lam = float(np.asarray(ker["lam"]))
    K = np.asarray(ker["K_tt"], np.float64)
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    oof = np.load(ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0.npz")

    # F_img
    t_f = time.time()
    Fpack = build_F_img(crisp, fev_tr_idx, cache_path=CACHE / "F_img_f0.npz", want_pretrained=True)
    log(f"F_img wall={time.time()-t_f:.1f}s branch_b={Fpack['branch_b']} "
        f"gabor={Fpack['gabor_only'].shape} plus={Fpack['gabor_plus'].shape}")
    ink32 = crisp.reshape(2408, 32, 2, 32, 2).mean((2, 4))

    # ── Step 1 FEV ──
    t1 = time.time()
    print("\n=== STEP1 Unseen-Glyph FEV Gate ===", flush=True)
    step1 = {}
    gate_pass = True
    for mouse in MICE:
        # EXP103-parity: within-day FEV on s1 4-rep means (not s1..s3 pool — that inflates FEV>1)
        Y_s1, Y_s1reps = extract_Y_UT([raw[mouse][0]])
        G, U, T = Y_s1.shape
        Y_flat = Y_s1.reshape(G, -1)
        y01 = Y_s1reps[:, :2].mean(1).reshape(G, -1)
        y23 = Y_s1reps[:, 2:].mean(1).reshape(G, -1)
        r2_full = corr_col(y01, y23)
        active = r2_full >= 0.05
        log(f"{mouse} active={active.mean()*100:.1f}% U={U} T={T} D={U*T}")

        # KRR baseline
        yhat_krr = krr_predict(Y_flat, K, lam, fev_tr_idx, fev_val_idx)
        med_k, w_k, _ = fev_metrics(yhat_krr, Y_flat[fev_val_idx], r2_full, active)
        # cross-day on val glyphs (s4)
        Y4, _ = extract_Y_UT([raw[mouse][3]])
        Y4f = Y4.reshape(G, -1)
        r_s4_krr = float(np.nanmean(corr_col(yhat_krr, Y4f[fev_val_idx])[active]))
        Y = Y_s1  # train twin on s1 targets for Step1 FEV

        row = {
            "exp74_RBF_KRR": dict(FEV_med=med_k, FEV_wmean=w_k, cross_r_s4=r_s4_krr),
        }

        for arm, Fkey in (("EXP104_GaborOnly", "gabor_only"), ("EXP104_GaborPlusPretrained", "gabor_plus")):
            Fimg = Fpack[Fkey]
            model = train_twin(Fimg, Y, fev_tr_idx, device, epochs=60, seed=104, ink32=ink32)
            Yhat = predict_Y(model, Fimg, device).reshape(G, -1)
            med, wmean, _ = fev_metrics(Yhat[fev_val_idx], Y_flat[fev_val_idx], r2_full, active)
            r_s4 = float(np.nanmean(corr_col(Yhat[fev_val_idx], Y4f[fev_val_idx])[active]))
            row[arm] = dict(FEV_med=med, FEV_wmean=wmean, cross_r_s4=r_s4, params=model.n_params())
            # stash winning model path later
            torch.save(
                {"state": model.state_dict(), "mu": model.mu_, "sd": model.sd_, "C": Fimg.shape[1], "U": U, "T": T},
                OUT / f"twin_{arm}_{mouse}.pt",
            )
            log(f"{mouse} {arm} FEV_wmean={wmean:.4f} (KRR={w_k:.4f}) Δ={wmean-w_k:+.4f}")

        # best EXP104 arm
        best_arm = max(
            ("EXP104_GaborOnly", "EXP104_GaborPlusPretrained"),
            key=lambda a: row[a]["FEV_wmean"],
        )
        delta = row[best_arm]["FEV_wmean"] - row["exp74_RBF_KRR"]["FEV_wmean"]
        row["best_arm"] = best_arm
        row["delta_wmean_vs_KRR"] = delta
        if delta < 0.02:
            gate_pass = False
        step1[mouse] = row

    print("\n-- Step1 FEV table --", flush=True)
    print(
        f"{'model':32s} | {'m1_med/wmean':>16s} | {'m2_med/wmean':>16s} | "
        f"{'m1_r_s4':>8s} | {'m2_r_s4':>8s} | {'Δwmean':>10s}",
        flush=True,
    )
    for model in ("exp74_RBF_KRR", "EXP104_GaborOnly", "EXP104_GaborPlusPretrained"):
        m1, m2 = step1["mice1"][model], step1["mice2"][model]
        d1 = m1["FEV_wmean"] - step1["mice1"]["exp74_RBF_KRR"]["FEV_wmean"]
        d2 = m2["FEV_wmean"] - step1["mice2"]["exp74_RBF_KRR"]["FEV_wmean"]
        print(
            f"{model:32s} | {m1['FEV_med']:.3f}/{m1['FEV_wmean']:.3f}      | "
            f"{m2['FEV_med']:.3f}/{m2['FEV_wmean']:.3f}      | "
            f"{m1['cross_r_s4']:8.3f} | {m2['cross_r_s4']:8.3f} | "
            f"{d1:+.3f}/{d2:+.3f}",
            flush=True,
        )
    gate_str = "PASS" if gate_pass else "STEP1_FEV_KILL"
    print(f"STEP1_GATE = {gate_str}", flush=True)
    report["step1"] = dict(results=step1, gate=gate_str, branch_b=Fpack["branch_b"], wall=time.time() - t1)
    log(f"Step1 wall={time.time()-t1:.1f}s")

    if not gate_pass:
        report["wall_total"] = time.time() - t_all
        report["step2"] = "SKIPPED_STEP1_FEV_KILL"
        (OUT / "REPORT_exp104.json").write_text(json.dumps(report, indent=2, default=float))
        print(f"\nWALL_TOTAL={report['wall_total']:.1f}s", flush=True)
        print("ALLOW_KAGGLE_SUBMIT=False STOP", flush=True)
        return

    # ── Step 2 ──
    t2 = time.time()
    print("\n=== STEP2 Standalone T2/T3 (ZERO KRR) ===", flush=True)
    # Row-perm + NegCtrl gates using mice1 T2 scorer
    mouse = "mice1"
    Y, _ = extract_Y_UT(raw[mouse][:3])
    best_arm = step1[mouse]["best_arm"]
    Fimg = Fpack["gabor_plus" if "Plus" in best_arm else "gabor_only"]
    # retrain on all glyphs s1..s3 for T2
    model = train_twin(Fimg, Y, np.arange(2408), device, epochs=40, seed=0, ink32=ink32)
    twin_tmpl = predict_Y(model, Fimg, device).reshape(2408, -1)  # Anscombe-space means approx via time_bank scale

    # Build query from s4 + emp templates from s1..s3 means in time_bank regular space
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in raw[mouse][:3]]
    fit_regs = [time_bank(x, p)[0] for x, p in zip(raw[mouse][:3], profiles)]
    fit_ans = [2 * np.sqrt(f + 0.375) for f in fit_regs]
    covpack = fit_cov_weights(fit_ans)
    q4, _ = time_bank(raw[mouse][3], np.mean(profiles, 0))
    emp_tmpl = np.mean([f.mean(1) for f in fit_ans], 0)
    # twin templates: map predicted Y (count-window space) through Anscombe
    twin_ans = 2 * np.sqrt(np.maximum(twin_tmpl, 0) + 0.375)

    L = score_precision(q4, twin_ans, covpack["cov"], covpack["fit_repeats"])
    # row perm gate
    perm = np.random.default_rng(0).permutation(len(q4))
    L_perm = score_precision(q4[perm], twin_ans, covpack["cov"], covpack["fit_repeats"])
    row_perm_max_diff = float(np.max(np.abs(L_perm - L[perm])))
    assert row_perm_max_diff < 1e-4, row_perm_max_diff
    # NegCtrl: shuffle template rows
    shuffle = np.random.default_rng(1).permutation(2408)
    L_neg = score_precision(q4, twin_ans[shuffle], covpack["cov"], covpack["fit_repeats"])
    h_neg, _ = hybrid(L_neg, ids, util, S)
    h_real, _ = hybrid(L, ids, util, S)
    assert h_neg < h_real - 5.0, (h_neg, h_real)
    log(f"row_perm_max_diff={row_perm_max_diff:.2e} NegCtrl_OCF={h_neg:.2f} real={h_real:.2f}")

    step2 = dict(row_perm_max_diff=row_perm_max_diff, NegCtrl_OCF=h_neg, tasks={})
    for mouse in MICE:
        best_arm = step1[mouse]["best_arm"]
        Fimg = Fpack["gabor_plus" if "Plus" in best_arm else "gabor_only"]
        Y, _ = extract_Y_UT(raw[mouse][:3])
        # average 3 seeds
        preds = []
        for seed in (0, 1, 2):
            m = train_twin(Fimg, Y, np.arange(2408), device, epochs=40, seed=seed, ink32=ink32)
            preds.append(predict_Y(m, Fimg, device).reshape(2408, -1))
        twin_tmpl = np.mean(preds, 0)
        twin_ans = 2 * np.sqrt(np.maximum(twin_tmpl, 0) + 0.375)
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in raw[mouse][:3]]
        fit_regs = [time_bank(x, p)[0] for x, p in zip(raw[mouse][:3], profiles)]
        fit_ans = [2 * np.sqrt(f + 0.375) for f in fit_regs]
        covpack = fit_cov_weights(fit_ans)
        emp_tmpl = np.mean([f.mean(1) for f in fit_ans], 0)
        q4, _ = time_bank(raw[mouse][3], np.mean(profiles, 0))
        yloc = np.arange(2408)
        arms = {}
        for name, g in (("pure_twin_g1.0", 1.0), ("twin0.96_emp0.04", 0.96)):
            L = score_mix(q4, twin_ans, emp_tmpl, covpack["cov"], covpack["fit_repeats"], gamma_twin=g)
            h, pred = hybrid(L, ids, util, S)
            arms[name] = {**topk(L, yloc), "hybrid_S": h}
        # T2_1 ref
        h_t21, _ = hybrid(oof[f"L_base_{mouse}"], ids, util, S)
        arms["T2_1_KRR_base"] = {"hybrid_S": h_t21}
        step2["tasks"][f"T2_{mouse}"] = arms
        log(f"T2 {mouse} pure={arms['pure_twin_g1.0']['hybrid_S']:.2f} T2_1={h_t21:.2f}")

        # Task 3: train reps 0,1,2 → test rep 3
        Y_tr_list = []
        for di, day in enumerate(raw[mouse][:3]):
            p = day.reshape(-1, *day.shape[-2:]).mean(0)
            reg, _ = time_bank(day[:, :3], p)
            U = day.shape[2]
            Y_tr_list.append(reg.mean(1).reshape(2408, U, N_WIN))
        Y_tr = np.mean(Y_tr_list, 0)
        m3 = train_twin(Fimg, Y_tr, np.arange(2408), device, epochs=40, seed=0, ink32=ink32)
        twin3 = predict_Y(m3, Fimg, device).reshape(2408, -1)
        twin3_ans = 2 * np.sqrt(np.maximum(twin3, 0) + 0.375)
        # score each session's rep3
        Ls, ys = [], []
        fit_regs3 = [time_bank(raw[mouse][d][:, :3], raw[mouse][d][:, :3].reshape(-1, *raw[mouse][d].shape[-2:]).mean(0))[0] for d in range(3)]
        fit_ans3 = [2 * np.sqrt(f + 0.375) for f in fit_regs3]
        for d in range(3):
            cov_d = fit_cov_weights([fit_ans3[d]])
            q, _ = time_bank(raw[mouse][d][:, 3:4], raw[mouse][d][:, :3].reshape(-1, *raw[mouse][d].shape[-2:]).mean(0))
            # pad query to 2 reps for var — duplicate
            if q.shape[1] == 1:
                q = np.concatenate([q, q], 1)
            emp_d = fit_ans3[d].mean(1)
            Ld = score_mix(q, twin3_ans, emp_d, cov_d["cov"], cov_d["fit_repeats"], 1.0)
            Ls.append(Ld)
            ys.append(np.arange(2408))
        L3 = np.concatenate(Ls, 0)
        y3 = np.concatenate(ys, 0)
        # per-block posterior hybrid
        scores = []
        preds = []
        for b in range(3):
            sl = slice(b * 2408, (b + 1) * 2408)
            h, pr = hybrid(L3[sl], ids, util, S, tau=0.36)
            scores.append(h)
            preds.append(pr)
        h3 = float(np.mean(scores))
        tk = topk(L3, y3)
        step2["tasks"][f"T3_{mouse}"] = {**tk, "hybrid_S": h3}
        log(f"T3 {mouse} standalone hybrid_S={h3:.2f} Top1={tk['Top1_pct']:.2f}%")

    report["step2"] = dict(data=step2, wall=time.time() - t2)
    report["wall_total"] = time.time() - t_all
    (OUT / "REPORT_exp104.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nWALL_TOTAL={report['wall_total']:.1f}s", flush=True)
    print("ALLOW_KAGGLE_SUBMIT=False STOP", flush=True)


if __name__ == "__main__":
    main()
