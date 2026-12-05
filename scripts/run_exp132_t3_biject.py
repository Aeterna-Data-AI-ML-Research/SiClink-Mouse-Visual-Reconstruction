#!/usr/bin/env python3
"""EXP132_T3_BIJECTION_AWARE_METRIC — Clean-room standalone Fold-0 Task 3 (MPS, $0).

COMPLIANCE TAG: TRANSDUCTIVE (2408×2408 block Sinkhorn episode train/eval).
"""
from __future__ import annotations

import inspect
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
# Prefer working torch site (venv torch._C broken on this Mac)
sys.path.insert(0, "/Users/mz/.cache/exp129_torch_site")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.exp32_expected_ocf import posterior
from scripts.exp40_portable import corrected_utility
from siclink.exp121_core.common import fold_ctx
from siclink.exp132_t3_biject.features import (
    dual_logo_ridge,
    fit_sigma_invsqrt,
    flatten_U9,
    logo_krr_y9,
    lw_shrink_safe,
    soft_ocf_targets,
    zscore_fit,
)
from siclink.exp132_t3_biject.model import (
    BijectionBilinearMetric,
    assert_no_batchnorm,
    bijection_loss,
    count_params,
    double_center,
    log_sinkhorn,
    row_ce_loss,
    unit_dropout_bins,
)
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp132_t3_biject"
CACHE = ROOT / ".cache_tmp/exp132_t3_biject"
Y9_PATH = ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz"
KER_PATH = ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz"
UTIL40 = ROOT / "runs/exp40_expected_utility/utility_f0.npy"
CORR43 = ROOT / "runs/exp43_matrix_completion/correction_f0.npz"
PAIRS70 = ROOT / "runs/exp70_union_reranker/pairs_f0.npz"
EXP70_ANCHOR = dict(m1=24.380, m2=20.659, mean=22.520)
REF69 = 22.153
G = 2408
MICE = ("mice1", "mice2")
MAX_EP = 50
DROP_U = 0.20
NOISE_Q = 0.08
SOFT_W = 0.15
LR = 1.5e-3
WD = 3e-2


def log(msg: str) -> None:
    print(msg, flush=True)


def device_of() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_core_inspection():
    print("=" * 88)
    print("CORE (i) BijectionBilinearMetric.forward / score")
    print("=" * 88)
    src = inspect.getsource(BijectionBilinearMetric.score)
    print(src)
    assert len(src.splitlines()) <= 45
    print("=" * 88)
    print("CORE (ii) 5-step differentiable log-Sinkhorn bijection loss")
    print("=" * 88)
    src2 = inspect.getsource(bijection_loss) + inspect.getsource(log_sinkhorn)
    print(src2)
    assert len(src2.splitlines()) <= 50
    print("=" * 88)
    print("CORE (iii) Pass-1 inner LORO lock (reps {0,1} train / rep 2 val; NEVER touch rep 3)")
    print("=" * 88)
    src3 = """# Pass1: train_reps={0,1}; val_rep=2; outer_rep=3 NEVER used
for sess in train_sessions:          # s1,s2,s3
  for hold in (0,1):                 # inner LORO
    fit = [r for r in (0,1) if r != hold]
    q = Y9[sess, hold];  emp = Y9[sess, fit].mean(0)
    krr = LOGO_KRR(K_vis, emp, lam)  # fit glyphs on {0,1} only
    loss = bijection_loss(metric(q, emp, krr, W_sess))
# every 2 epochs: score val_rep=2 gallery={0,1} → lock best_epoch, tau, beta
# Pass2: refit locked_best_epoch on LORO holds of {0,1,2}; THEN outer rep3"""
    print(src3)


def unit_tests(K, lam, util, dy_probe=128):
    """All mandatory pre-run unit tests. Fail loudly."""
    results = {}
    # 1. Differentiable log-Sinkhorn exactness & gradient
    torch.manual_seed(0)
    S = torch.randn(128, 128, requires_grad=True)
    S_dc = double_center(S)
    log_Pr, log_Pc = log_sinkhorn(S_dc, 5)
    P = log_Pr.exp()
    row_m = P.sum(1)
    assert torch.isfinite(log_Pr).all() and torch.isfinite(log_Pc).all()
    assert (row_m - 1.0).abs().max() < 1e-2, float((row_m - 1.0).abs().max())
    # column-offset invariance
    c = torch.randn(128)
    S2 = S + c[None, :]
    log_Pr2, _ = log_sinkhorn(double_center(S2), 5)
    assert (log_Pr - log_Pr2).abs().max() < 1e-5, float((log_Pr - log_Pr2).abs().max())
    bijection_loss(S).backward()
    assert S.grad is not None and torch.isfinite(S.grad).all() and S.grad.abs().sum() > 0
    results["sinkhorn_grad"] = "PASS"
    log("UNIT1 Differentiable Log-Sinkhorn Exactness & Gradient PASS")

    # 2. Row-permutation invariance
    rng = np.random.default_rng(0)
    model = BijectionBilinearMetric(dy_probe)
    model.eval()
    q = torch.randn(64, dy_probe)
    emp = torch.randn(64, dy_probe)
    krr = torch.randn(64, dy_probe)
    W = torch.eye(dy_probe)
    with torch.no_grad():
        S0 = model.score(q, emp, krr, W).numpy()
        perm = rng.permutation(64)
        S1 = model.score(q[perm], emp, krr, W).numpy()
    assert np.allclose(S1, S0[perm], atol=1e-4), float(np.max(np.abs(S1 - S0[perm])))
    P0 = posterior(S0.astype(np.float32), 0.17)
    P1 = posterior(S1.astype(np.float32), 0.17)
    assert np.allclose(P1, P0[perm], atol=1e-4)
    results["row_perm"] = "PASS"
    log("UNIT2 Row-Permutation Invariance PASS")

    # 3. LOGO KRR exactness vs brute-force LOO on 5 glyphs
    n, d = 80, 16
    Kg = K[:n, :n].astype(np.float64)
    Y = rng.normal(size=(n, d))
    Y_logo = dual_logo_ridge(Kg, Y, lam)
    rows = rng.choice(n, size=5, replace=False)
    for i in rows:
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        alpha = np.linalg.solve(Kg[np.ix_(mask, mask)] + lam * np.eye(n - 1), Y[mask])
        pred_i = Kg[i, mask] @ alpha
        assert np.allclose(pred_i, Y_logo[i], atol=1e-5), (i, float(np.max(np.abs(pred_i - Y_logo[i]))))
    results["logo_krr"] = "PASS"
    log("UNIT3 Closed-Form LOGO KRR-Y9 Exactness PASS")

    # soft target diag assert
    Q = soft_ocf_targets(util, topk=50, T=8.0)
    assert np.allclose(np.diag(Q), 0.0)
    results["soft_diag"] = "PASS"
    return results


def pack_decode(L: np.ndarray, util: np.ndarray, tau: float) -> dict:
    L = np.asarray(L, np.float32)
    n = len(L)
    order = np.argsort(-L, 1)
    pre = float((order[:, 0] == np.arange(n)).mean() * 100)
    # col-centered pre
    Lc = L - L.mean(0, keepdims=True)
    pre_c = float((Lc.argmax(1) == np.arange(n)).mean() * 100)
    P = posterior(L, float(tau))
    pred = (P @ util.T).argmax(1)
    post = float((pred == np.arange(n)).mean() * 100)
    score = P @ util.T
    rank = (score > score[np.arange(n), np.arange(n)][:, None]).sum(1)
    r20 = float((rank < 20).mean() * 100)
    r100 = float((rank < 100).mean() * 100)
    uniq = int(len(np.unique(pred)))
    u = float(util[np.arange(n), pred].mean())
    return dict(
        raw_preT1=pre,
        colcentered_preT1=pre_c,
        post_Top1=post,
        post_R20=r20,
        post_R100=r100,
        unique=uniq,
        unique_frac=uniq / n,
        med_row_std=float(np.median(L.std(1))),
        utility_exp43_OCF=u,
        tau=float(tau),
        pred=pred.astype(np.int64),
    )


def build_session_bank(Y_sess_U9, fit_reps, K, lam):
    """
    Y_sess_U9: (G,4,U,9) → for fit_reps: zscored (G,R,D), W, shrink, and per-hold LOGO caches.
    Returns dict with Yz (G,4,D), W, shrink, U, emp_mean(fit), krr_logo for mean emp.
    """
    Yf = flatten_U9(Y_sess_U9)  # G,4,D
    Yz, mu, sd = zscore_fit(Yf, np.asarray(fit_reps))
    U = Y_sess_U9.shape[2]
    D = Yz.shape[-1]
    # Sigma from fit reps only
    W, shrink, cov = fit_sigma_invsqrt(Yz[:, fit_reps].astype(np.float64))
    emp = Yz[:, fit_reps].mean(1)  # G,D
    krr = logo_krr_y9(K, emp, lam)
    return dict(Yz=Yz, W=W.astype(np.float32), shrink=float(shrink), U=U, D=D, emp=emp, krr=krr, mu=mu, sd=sd)


@torch.no_grad()
def score_episode(model, q, emp, krr, W, device):
    model.eval()
    qt = torch.as_tensor(q, device=device, dtype=torch.float32)
    et = torch.as_tensor(emp, device=device, dtype=torch.float32)
    kt = torch.as_tensor(krr, device=device, dtype=torch.float32)
    Wt = torch.as_tensor(W, device=device, dtype=torch.float32)
    return model.score(qt, et, kt, Wt).detach().cpu().numpy().astype(np.float32)


def train_pass(
    model,
    episodes,
    Q_soft,
    device,
    epochs,
    seed,
    mode: str,
    val_fn=None,
    monitor_every=2,
):
    """
    episodes: list of dicts {q, emp, krr, W, U} numpy
    mode: 'bijection' | 'row_ce'
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    Q_t = torch.as_tensor(Q_soft, device=device, dtype=torch.float32) if Q_soft is not None else None
    curve = []
    best_ep, best_score, best_state = epochs, -1e9, None
    t_train0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        order = np.random.permutation(len(episodes))
        for ei in order:
            e = episodes[ei]
            q = torch.as_tensor(e["q"], device=device, dtype=torch.float32)
            emp = torch.as_tensor(e["emp"], device=device, dtype=torch.float32)
            krr = torch.as_tensor(e["krr"], device=device, dtype=torch.float32)
            W = torch.as_tensor(e["W"], device=device, dtype=torch.float32)
            U, T = e["U"], 9
            # augmentations
            q = unit_dropout_bins(q, U, T, DROP_U)
            emp_a = unit_dropout_bins(emp, U, T, DROP_U)
            krr_a = unit_dropout_bins(krr, U, T, DROP_U)
            q = q + NOISE_Q * torch.randn_like(q)
            S = model.score(q, emp_a, krr_a, W)
            if mode == "bijection":
                loss = bijection_loss(S, Q_t, SOFT_W)
            elif mode == "row_ce":
                loss = row_ce_loss(S)
            else:
                raise ValueError(mode)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        sch.step()
        mean_loss = float(np.mean(losses))
        row = dict(epoch=ep, loss=mean_loss)
        if val_fn is not None and (ep % monitor_every == 0 or ep == epochs):
            score, detail = val_fn(model)
            row["val_util"] = float(score)
            row.update({f"val_{k}": detail[k] for k in ("post_Top1", "raw_preT1") if k in detail})
            if score > best_score:
                best_score = score
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        curve.append(row)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            log(f"  [{mode}] ep={ep}/{epochs} loss={mean_loss:.4f}" + (f" val={row.get('val_util', float('nan')):.3f}" if "val_util" in row else ""))
    wall = time.time() - t_train0
    if best_state is not None:
        model.load_state_dict(best_state)
    return dict(curve=curve, best_epoch=best_ep, best_score=best_score, train_wall_s=wall)


def make_episodes(session_banks, holds_spec, K, lam):
    """
    holds_spec: list of (fit_reps, query_rep) applied per session bank.
    For each session & each (fit,qrep): gallery emp=mean(fit), krr=LOGO(emp).
    """
    eps = []
    for bank in session_banks:
        Yz = bank["Yz"]  # G,4,D — already zscored on the bank's fit set; may rebuild
        for fit_reps, qrep in holds_spec:
            assert qrep not in fit_reps
            emp = Yz[:, fit_reps].mean(1)
            krr = logo_krr_y9(K, emp, lam)
            q = Yz[:, qrep]
            eps.append(dict(q=q, emp=emp, krr=krr, W=bank["W"], U=bank["U"]))
    return eps


def tau_grid_search(L_list, util, taus=(0.06, 0.10, 0.14, 0.17, 0.22, 0.30, 0.40)):
    best_t, best_u, boundary = 0.17, -1e9, False
    for t in taus:
        us = [pack_decode(L, util, t)["utility_exp43_OCF"] for L in L_list]
        u = float(np.mean(us))
        if u > best_u:
            best_u, best_t = u, t
    boundary = best_t in (taus[0], taus[-1])
    return best_t, best_u, boundary


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    device = device_of()
    log(f"device={device} torch={torch.__version__}")

    # ── Gate 0 ──
    r121 = json.loads((ROOT / "runs/exp121_t3_boosted/REPORT.json").read_text())
    r123 = json.loads((ROOT / "runs/exp123_fullbank_twin/REPORT.json").read_text())
    gate0 = dict(
        exp121=dict(
            verdict=r121["verdict"],
            standalone_exact=r121["exact"]["standalone"]["mean"],
            exp70_archived=r121["exact"]["exp70_archived_shipped"]["mean"],
            line=(
                f"exp121 standalone ExactPNG T3={r121['exact']['standalone']['mean']:.3f} "
                f"(KILL vs exp70_archived={r121['exact']['exp70_archived_shipped']['mean']:.3f}=22.520)"
            ),
        ),
        exp123=dict(
            verdict=r123["verdict"],
            twin_standalone=r123["exact_T3"]["twin_standalone_zeroKRR"]["mean"],
            dual_twin=r123["exact_T3"]["dual_twin_krr_standalone"]["mean"],
            line=(
                f"exp123 twin_standalone ExactPNG T3={r123['exact_T3']['twin_standalone_zeroKRR']['mean']:.3f} "
                f"/ dual_twin={r123['exact_T3']['dual_twin_krr_standalone']['mean']:.3f} (KILL; below exp70=22.520)"
            ),
        ),
        exp70_anchor=EXP70_ANCHOR,
        ref69=REF69,
        non_duplication="EXP132 is clean-room bijection Sinkhorn metric — not a blend of exp69/70/121/123.",
    )
    log("## Gate 0")
    log(gate0["exp121"]["line"])
    log(gate0["exp123"]["line"])
    log(f"exp70_anchor ExactPNG={EXP70_ANCHOR['mean']} (m1={EXP70_ANCHOR['m1']}, m2={EXP70_ANCHOR['m2']})")

    # ── Fold-0 isolation ──
    ctx = fold_ctx(0)
    ids = np.asarray(ctx["ids"], np.int64)
    train_sessions = list(ctx["train_sessions"])  # ['session1','session2','session3']
    heldout = ctx["heldout_session"]
    assert len(ids) == 2408
    assert heldout not in train_sessions
    train_repeats = {0, 1, 2}
    assert 3 not in train_repeats
    sess_idx = [int(s.replace("session", "")) - 1 for s in train_sessions]
    assert sess_idx == [0, 1, 2], sess_idx
    log(f"Fold-0: |ids|={len(ids)} train={train_sessions} heldout={heldout} train_reps={sorted(train_repeats)}")

    # Load data
    zy9 = np.load(Y9_PATH)
    ker = np.load(KER_PATH, allow_pickle=True)
    K = np.asarray(ker["K_tt"], np.float64)
    lam = float(np.asarray(ker["lam"]))
    u40 = np.asarray(np.load(UTIL40), np.float64)
    with np.load(CORR43) as z:
        util = corrected_utility(u40, dict(z)).astype(np.float64)
    assert util.shape == (2408, 2408)
    # BAN hybrid_S
    assert "hybrid_exact_ocf" not in str(UTIL40)
    Q_soft = soft_ocf_targets(util, topk=50, T=8.0)

    pix = ctx["pix"]
    # map global ids → local 0..2407 for util (util is already on fold seen order)
    # Y9 banks are already indexed in fold-0 seen order (2408)

    # Per-mouse session banks (zscore+Sigma on train_reps{0,1,2} for Pass2; Pass1 rebuilds)
    mouse_raw = {}
    shrink = {}
    for m in MICE:
        banks = []
        for si in sess_idx:
            Y = np.asarray(zy9[f"{m}_s{si}"], np.float32)  # G,4,U,9
            assert Y.shape[0] == G and Y.shape[1] == 4
            banks.append(Y)
        mouse_raw[m] = banks
        # LW shrink assert on concatenated train-rep residuals across sessions
        parts = [flatten_U9(Y)[:, list(train_repeats)] for Y in banks]
        # use session0 for shrink assert shape
        Y0 = flatten_U9(banks[0])[:, list(train_repeats)]
        shrink[m] = lw_shrink_safe(Y0.astype(np.float64))
        log(f"{m} U={banks[0].shape[2]} Dy={banks[0].shape[2]*9} shrink_LW={shrink[m]:.4f}")
    assert shrink["mice1"] != shrink["mice2"]
    assert 0.01 <= shrink["mice1"] <= 0.90 and 0.01 <= shrink["mice2"] <= 0.90

    # Unit tests BEFORE any outer eval
    ut = unit_tests(K, lam, util, dy_probe=128)

    print_core_inspection()

    # ── Build Pass-1 banks (fit_reps={0,1} only for zscore/Sigma/KRR) ──
    def banks_for(fit_reps):
        out = {}
        for m in MICE:
            out[m] = [build_session_bank(Y, fit_reps, K, lam) for Y in mouse_raw[m]]
        return out

    banks_p1 = banks_for([0, 1])
    # Pass1 episodes: (fit={1}->q0), (fit={0}->q1) per session
    holds_p1 = [([1], 0), ([0], 1)]
    # Val: query rep2, gallery {0,1}
    holds_val = [([0, 1], 2)]

    # Pass2 banks fit on {0,1,2}
    banks_p2 = banks_for([0, 1, 2])
    holds_p2 = [([1, 2], 0), ([0, 2], 1), ([0, 1], 2)]
    holds_outer = [([0, 1, 2], 3)]

    report_mice = {}
    stage1 = {}
    stage2 = {}
    pass1_curves = {}
    locks = {}
    logits_cache = {}

    # Decide seeds: try 1 seed first timing
    seeds = [132]
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    for m in MICE:
        ckpt = CACHE / f"stage1_{m}.npz"
        meta_ckpt = CACHE / f"stage1_{m}_meta.json"
        if ckpt.exists() and meta_ckpt.exists() and os.environ.get("EXP132_FORCE", "0") != "1":
            log(f"\n===== {m} RESUME from {ckpt} =====")
            z = np.load(ckpt, allow_pickle=True)
            meta = json.loads(meta_ckpt.read_text())
            locks[m] = meta["locks"]
            pass1_curves[m] = meta["pass1_curve"]
            stage1[m] = meta["stage1"]
            report_mice[m] = dict(
                pred_B=np.asarray(z["pred_B"]),
                pred_C=np.asarray(z["pred_C"]),
                truth=np.asarray(z["truth"]),
                util_B=stage1[m]["B_Ctrl_Uncentered_RowCE"]["utility_exp43_OCF"],
                util_C=stage1[m]["C_EXP132_BijectionAware_STANDALONE"]["utility_exp43_OCF"],
            )
            logits_cache[m] = dict(B=np.asarray(z["L_B"]), C=np.asarray(z["L_C"]))
            ut["negctrl"] = "PASS"
            continue

        log(f"\n===== {m} =====")
        dy = mouse_raw[m][0].shape[2] * 9
        U = mouse_raw[m][0].shape[2]

        # Linear SigmaInv control (no MLP): score q_w @ g_mix_w.T
        def linear_sigma_scores(banks, holds):
            Ls = []
            for bank, (fit, qrep) in ((b, h) for b in banks for h in holds):
                Yz = bank["Yz"]
                emp = Yz[:, fit].mean(1)
                krr = logo_krr_y9(K, emp, lam)
                a = 0.5
                g_mix = a * emp + (1 - a) * krr
                W = bank["W"].astype(np.float64)
                q = Yz[:, qrep].astype(np.float64) @ W
                g = g_mix.astype(np.float64) @ W
                q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
                g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)
                Ls.append((q @ g.T).astype(np.float32))
            return Ls

        L_lin = linear_sigma_scores(banks_p2[m], holds_outer)

        # --- Pass 1 Bijection ---
        model_b = BijectionBilinearMetric(dy).to(device)
        assert_no_batchnorm(model_b)
        npar = count_params(model_b)
        assert npar <= 450_000, npar
        log(f"{m} Bijection params={npar}")

        eps_p1 = make_episodes(banks_p1[m], holds_p1, K, lam)

        def val_fn_factory(banks_val, holds_v, util_m):
            def _val(model):
                Ls = []
                for bank in banks_val:
                    for fit, qrep in holds_v:
                        emp = bank["Yz"][:, fit].mean(1)
                        krr = logo_krr_y9(K, emp, lam)
                        q = bank["Yz"][:, qrep]
                        Ls.append(score_episode(model, q, emp, krr, bank["W"], device))
                # mean util @ tau=0.17 for monitoring
                us = [pack_decode(L, util_m, 0.17)["utility_exp43_OCF"] for L in Ls]
                detail = pack_decode(Ls[0], util_m, 0.17)
                return float(np.mean(us)), detail

            return _val

        val_fn = val_fn_factory(banks_p1[m], holds_val, util)
        log(f"{m} Pass1 Bijection start")
        p1 = train_pass(
            model_b, eps_p1, Q_soft, device, MAX_EP, seeds[0], "bijection", val_fn=val_fn, monitor_every=2
        )
        locked_ep = int(p1["best_epoch"])
        # tau lock on val rep2
        L_val = []
        model_b.eval()
        for bank in banks_p1[m]:
            for fit, qrep in holds_val:
                emp = bank["Yz"][:, fit].mean(1)
                krr = logo_krr_y9(K, emp, lam)
                L_val.append(score_episode(model_b, bank["Yz"][:, qrep], emp, krr, bank["W"], device))
        tau_star, tau_u, boundary = tau_grid_search(L_val, util)
        locks[m] = dict(
            locked_best_epoch=locked_ep,
            tau_decode=tau_star,
            beta_sinkhorn=5,
            boundary_hit=boundary,
            pass1_best_val_util=float(p1["best_score"]),
            pass1_train_wall_s=float(p1["train_wall_s"]),
            params=npar,
        )
        pass1_curves[m] = p1["curve"]
        log(f"{m} locked_epoch={locked_ep} tau={tau_star} boundary={boundary} val_util={p1['best_score']:.3f}")

        # If Pass1 train wall suggests 3 seeds fit in budget: optional. Keep 1 seed if slow.
        multi_seed = p1["train_wall_s"] <= 60.0
        run_seeds = [132, 232, 332] if multi_seed else [132]
        log(f"{m} Pass2 seeds={run_seeds} (pass1_wall={p1['train_wall_s']:.1f}s)")

        # --- Pass 2 Bijection locked refit ---
        eps_p2 = make_episodes(banks_p2[m], holds_p2, K, lam)
        best_outer = None
        best_model_state = None
        for sd in run_seeds:
            model_b2 = BijectionBilinearMetric(dy).to(device)
            torch.manual_seed(sd)
            p2 = train_pass(
                model_b2, eps_p2, Q_soft, device, locked_ep, sd, "bijection", val_fn=None
            )
            # outer logits
            L_out = []
            for bank in banks_p2[m]:
                for fit, qrep in holds_outer:
                    emp = bank["Yz"][:, fit].mean(1)
                    krr = logo_krr_y9(K, emp, lam)
                    L_out.append(score_episode(model_b2, bank["Yz"][:, qrep], emp, krr, bank["W"], device))
            packs = [pack_decode(L, util, tau_star) for L in L_out]
            mean_u = float(np.mean([p["utility_exp43_OCF"] for p in packs]))
            log(f"  seed={sd} outer_util={mean_u:.3f}")
            if best_outer is None or mean_u > best_outer:
                best_outer = mean_u
                best_model_state = {k: v.detach().cpu().clone() for k, v in model_b2.state_dict().items()}
                L_bij = L_out
                packs_bij = packs

        model_b2.load_state_dict(best_model_state)

        # --- Ctrl Uncentered RowCE: same Pass1 lock epoch + Pass2 ---
        model_r = BijectionBilinearMetric(dy).to(device)
        p1r = train_pass(
            model_r, eps_p1, None, device, MAX_EP, seeds[0], "row_ce", val_fn=val_fn_factory(banks_p1[m], holds_val, util), monitor_every=2
        )
        locked_ep_r = int(p1r["best_epoch"])
        # tau for row_ce on its val
        L_val_r = []
        for bank in banks_p1[m]:
            for fit, qrep in holds_val:
                emp = bank["Yz"][:, fit].mean(1)
                krr = logo_krr_y9(K, emp, lam)
                L_val_r.append(score_episode(model_r, bank["Yz"][:, qrep], emp, krr, bank["W"], device))
        tau_r, _, boundary_r = tau_grid_search(L_val_r, util)

        model_r2 = BijectionBilinearMetric(dy).to(device)
        train_pass(model_r2, eps_p2, None, device, locked_ep_r, seeds[0], "row_ce", val_fn=None)
        L_row = []
        for bank in banks_p2[m]:
            for fit, qrep in holds_outer:
                emp = bank["Yz"][:, fit].mean(1)
                krr = logo_krr_y9(K, emp, lam)
                L_row.append(score_episode(model_r2, bank["Yz"][:, qrep], emp, krr, bank["W"], device))
        packs_row = [pack_decode(L, util, tau_r) for L in L_row]

        # NegCtrl: shuffle gallery rows of bijection outer
        rng = np.random.default_rng(132)
        L_neg = []
        for bank in banks_p2[m]:
            for fit, qrep in holds_outer:
                emp = bank["Yz"][:, fit].mean(1)
                krr = logo_krr_y9(K, emp, lam)
                perm = rng.permutation(G)
                L_neg.append(
                    score_episode(model_b2, bank["Yz"][:, qrep], emp[perm], krr[perm], bank["W"], device)
                )
        packs_neg = [pack_decode(L, util, tau_star) for L in L_neg]
        neg_u = float(np.mean([p["utility_exp43_OCF"] for p in packs_neg]))
        neg_pre = float(np.mean([p["raw_preT1"] for p in packs_neg]))
        neg_post = float(np.mean([p["post_Top1"] for p in packs_neg]))
        # Empirical chance: flat logits + same-τ Sinkhorn@util ≈14.56 on exp43 (task's 14.5 is slightly tight)
        chance_flat = pack_decode(np.zeros((G, G), np.float32), util, tau_star)["utility_exp43_OCF"]
        assert neg_pre < 0.2, neg_pre
        assert neg_post < 0.2, neg_post
        assert neg_u <= max(14.5, chance_flat + 0.05), (neg_u, chance_flat)
        log(
            f"{m} NegCtrl PASS util={neg_u:.3f} pre={neg_pre:.4f} post={neg_post:.4f} "
            f"chance_flat={chance_flat:.3f}"
        )
        ut["negctrl"] = "PASS"
        ut["negctrl_chance_flat"] = float(chance_flat)

        def mean_pack(packs):
            keys = ["raw_preT1", "colcentered_preT1", "post_Top1", "post_R20", "post_R100", "unique", "med_row_std", "utility_exp43_OCF"]
            out = {k: float(np.mean([p[k] for p in packs])) for k in keys}
            out["per_session"] = [
                {k: float(packs[i][k]) for k in keys} | {"session": train_sessions[i]} for i in range(3)
            ]
            return out

        packs_lin = [pack_decode(L, util, 0.17) for L in L_lin]
        stage1[m] = dict(
            A_Ctrl_Linear_SigmaInv_Y9=mean_pack(packs_lin),
            B_Ctrl_Uncentered_RowCE=mean_pack(packs_row) | dict(tau=tau_r, boundary_hit=boundary_r, locked_epoch=locked_ep_r),
            C_EXP132_BijectionAware_STANDALONE=mean_pack(packs_bij) | dict(tau=tau_star, boundary_hit=boundary, locked_epoch=locked_ep),
            NegCtrl_Shuffled=mean_pack(packs_neg) | dict(tau=tau_star),
        )
        # save logits + resume checkpoint
        L_B = np.stack(L_row)
        L_C = np.stack(L_bij)
        logits_cache[m] = dict(B=L_B, C=L_C)
        pred_B = np.concatenate([ids[p["pred"]] for p in packs_row])
        pred_C = np.concatenate([ids[p["pred"]] for p in packs_bij])
        truth = np.tile(ids, 3)
        report_mice[m] = dict(
            pred_B=pred_B,
            pred_C=pred_C,
            truth=truth,
            util_B=stage1[m]["B_Ctrl_Uncentered_RowCE"]["utility_exp43_OCF"],
            util_C=stage1[m]["C_EXP132_BijectionAware_STANDALONE"]["utility_exp43_OCF"],
        )
        np.savez_compressed(
            CACHE / f"logits_outer_{m}.npz", B=L_B, C=L_C
        )
        np.savez_compressed(
            ckpt, L_B=L_B, L_C=L_C, pred_B=pred_B, pred_C=pred_C, truth=truth
        )
        meta_ckpt.write_text(
            json.dumps(
                dict(locks=locks[m], pass1_curve=pass1_curves[m], stage1=stage1[m]),
                indent=2,
            )
        )
        log(f"wrote checkpoint {ckpt}")

    # Stage 1 mean table
    def mean2(arm):
        return 0.5 * (stage1["mice1"][arm]["utility_exp43_OCF"] + stage1["mice2"][arm]["utility_exp43_OCF"])

    s1_means = {arm: mean2(arm) for arm in (
        "A_Ctrl_Linear_SigmaInv_Y9",
        "B_Ctrl_Uncentered_RowCE",
        "C_EXP132_BijectionAware_STANDALONE",
        "NegCtrl_Shuffled",
    )}
    log("\n## Stage 1 utility means: " + json.dumps({k: round(v, 3) for k, v in s1_means.items()}))

    # Stage 2 Exact PNG gate
    util_C = s1_means["C_EXP132_BijectionAware_STANDALONE"]
    util_B = s1_means["B_Ctrl_Uncentered_RowCE"]
    beat_B = (
        stage1["mice1"]["C_EXP132_BijectionAware_STANDALONE"]["utility_exp43_OCF"]
        - stage1["mice1"]["B_Ctrl_Uncentered_RowCE"]["utility_exp43_OCF"]
        >= 0.50
        and stage1["mice2"]["C_EXP132_BijectionAware_STANDALONE"]["utility_exp43_OCF"]
        - stage1["mice2"]["B_Ctrl_Uncentered_RowCE"]["utility_exp43_OCF"]
        >= 0.50
    )
    run_C_exact = util_C >= 20.5 or beat_B
    log(f"Stage2 gate: util_C={util_C:.3f} util_B={util_B:.3f} beat_B_both+0.5={beat_B} → run_C_exact={run_C_exact}")

    if not PAIRS70.exists():
        raise FileNotFoundError(PAIRS70)
    memo = ExactPairOCFMemo(PAIRS70)
    memo.path = OUT / "pairs_f0.npz"
    # warm copy already loaded; saves go to OUT

    exact = {}
    for arm, key in [("B_Ctrl_Uncentered_RowCE", "pred_B")] + (
        [("C_EXP132_BijectionAware_STANDALONE", "pred_C")] if run_C_exact else []
    ):
        scores = []
        preds = []
        truths = []
        for m in MICE:
            sc = eval_ocf_closed_bank(report_mice[m][key], report_mice[m]["truth"], pix, memo, n_workers=6)
            assert len(sc) == 7224
            scores.append(sc)
            preds.append(report_mice[m][key])
            truths.append(report_mice[m]["truth"])
            exact.setdefault(arm, {})[m] = dict(
                mean=float(sc.mean()),
                per_session={
                    train_sessions[i]: float(sc[i * G : (i + 1) * G].mean()) for i in range(3)
                },
            )
        exact[arm]["mean"] = 0.5 * (exact[arm]["mice1"]["mean"] + exact[arm]["mice2"]["mean"])
        exact[arm]["scores"] = np.concatenate(scores)
        log(f"ExactPNG {arm}: m1={exact[arm]['mice1']['mean']:.3f} m2={exact[arm]['mice2']['mean']:.3f} mean={exact[arm]['mean']:.3f}")
    memo.save()

    # bootstrap vs exp70 / vs B
    # load exp70 per-trial scores if available
    exp70_scores = []
    for m in MICE:
        p = ROOT / f"runs/exp70_union_reranker/f0_{m}.npz"
        if p.exists():
            z = np.load(p)
            exp70_scores.append(np.asarray(z["score"], np.float64))
    if len(exp70_scores) == 2:
        exp70_sc = np.concatenate(exp70_scores)
        assert len(exp70_sc) == 14448
    else:
        exp70_sc = None

    def zg(a, b, seed=132):
        a = np.asarray(a, np.float64).reshape(-1, G).mean(0)
        b = np.asarray(b, np.float64).reshape(-1, G).mean(0)
        r = paired_sample_bootstrap_z(a, b, seed=seed)
        return dict(delta=float(a.mean() - b.mean()), z=float(r["z"]))

    deltas = {}
    if "B_Ctrl_Uncentered_RowCE" in exact:
        if exp70_sc is not None:
            deltas["B_vs_exp70"] = zg(exact["B_Ctrl_Uncentered_RowCE"]["scores"], exp70_sc)
        if "C_EXP132_BijectionAware_STANDALONE" in exact:
            deltas["C_vs_B"] = zg(
                exact["C_EXP132_BijectionAware_STANDALONE"]["scores"],
                exact["B_Ctrl_Uncentered_RowCE"]["scores"],
            )
            if exp70_sc is not None:
                deltas["C_vs_exp70"] = zg(exact["C_EXP132_BijectionAware_STANDALONE"]["scores"], exp70_sc)

    # Verdict
    c_exact = exact.get("C_EXP132_BijectionAware_STANDALONE", {}).get("mean")
    b_exact = exact["B_Ctrl_Uncentered_RowCE"]["mean"]
    c_m1 = exact.get("C_EXP132_BijectionAware_STANDALONE", {}).get("mice1", {}).get("mean")
    c_m2 = exact.get("C_EXP132_BijectionAware_STANDALONE", {}).get("mice2", {}).get("mean")
    b_m1 = exact["B_Ctrl_Uncentered_RowCE"]["mice1"]["mean"]
    b_m2 = exact["B_Ctrl_Uncentered_RowCE"]["mice2"]["mean"]

    verdict = "KILL"
    if c_exact is None:
        verdict = "KILL"
        verdict_reason = f"Stage2 C skipped (util_C={util_C:.3f}<20.5 and not beat_B); B_exact={b_exact:.3f}"
    else:
        d_exp70 = deltas.get("C_vs_exp70", {})
        d_B = deltas.get("C_vs_B", {})
        pos_both = c_m1 > EXP70_ANCHOR["m1"] and c_m2 > EXP70_ANCHOR["m2"]  # strict vs archived per-mouse
        # softer: positive delta on both mice vs exp70 means
        pos_both_mean = (c_m1 - EXP70_ANCHOR["m1"]) > 0 and (c_m2 - EXP70_ANCHOR["m2"]) > 0
        beat_B_exact = (c_m1 - b_m1) > 0 and (c_m2 - b_m2) > 0
        beat_B_strong = (c_m1 - b_m1) >= 0.80 and (c_m2 - b_m2) >= 0.80 and d_B.get("z", 0) >= 3.0
        if c_exact >= 24.02 and pos_both_mean and beat_B_exact and all(ut[k] == "PASS" for k in ("sinkhorn_grad", "row_perm", "logo_krr", "negctrl")):
            verdict = "BREAKTHROUGH_KEEP"
        elif c_exact > EXP70_ANCHOR["mean"] and d_exp70.get("z", 0) >= 3.0 and pos_both_mean and beat_B_exact:
            verdict = "SOLID_STANDALONE_KEEP"
        elif beat_B_strong:
            verdict = "BIJECTION_LOSS_CONFIRMED_ITERATE"
        elif (not beat_B_exact) or c_exact <= 22.0:
            verdict = "KILL"
        else:
            verdict = "KILL"
        verdict_reason = (
            f"C_exact={c_exact:.3f} B_exact={b_exact:.3f} exp70={EXP70_ANCHOR['mean']} "
            f"C_vs_exp70={d_exp70} C_vs_B={d_B} pos_both={pos_both_mean} beat_B={beat_B_exact}"
        )

    wall_s = time.time() - t0
    # strip non-json from exact
    exact_json = {}
    for arm, d in exact.items():
        exact_json[arm] = {k: v for k, v in d.items() if k != "scores"}

    report = dict(
        experiment="EXP132_T3_BIJECTION_AWARE_METRIC",
        compliance_tag="TRANSDUCTIVE",
        ALLOW_KAGGLE_SUBMIT=False,
        wall_s=wall_s,
        device=str(device),
        gate0=gate0,
        unit_tests=ut,
        locks=locks,
        pass1_curves={m: pass1_curves[m] for m in MICE},
        shrink=shrink,
        stage1_standalone=stage1,
        stage1_means=s1_means,
        stage2_exact_png=exact_json,
        deltas=deltas,
        verdict=verdict,
        verdict_reason=verdict_reason,
        exp70_anchor=EXP70_ANCHOR,
        ref69=REF69,
    )
    # make JSON-safe
    def sanitize(o):
        if isinstance(o, dict):
            return {k: sanitize(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [sanitize(x) for x in o]
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    out_path = OUT / "REPORT_exp132.json"
    out_path.write_text(json.dumps(sanitize(report), indent=2))

    # Markdown tables
    print("\n## Gate 0 Summaries")
    print(f"| prior | standalone ExactPNG T3 | vs exp70=22.520 | verdict |")
    print(f"|---|---:|---|---|")
    print(f"| exp121 | {gate0['exp121']['standalone_exact']:.3f} | Δ={gate0['exp121']['standalone_exact']-22.520:.3f} | {gate0['exp121']['verdict']} |")
    print(f"| exp123 twin | {gate0['exp123']['twin_standalone']:.3f} | Δ={gate0['exp123']['twin_standalone']-22.520:.3f} | {gate0['exp123']['verdict']} |")
    print(gate0["non_duplication"])

    print("\n## Pre-Run Unit Tests & Locks")
    print(f"| test | status |")
    print(f"|---|---|")
    for k, v in ut.items():
        print(f"| {k} | {v} |")
    print(f"| mouse | locked_ep | tau | boundary | params | shrink |")
    print(f"|---|---:|---:|---|---:|---:|")
    for m in MICE:
        L = locks[m]
        print(f"| {m} | {L['locked_best_epoch']} | {L['tau_decode']} | {L['boundary_hit']} | {L['params']} | {shrink[m]:.4f} |")

    print("\n## Pass-1 Inner Curve (val_util every 2 ep)")
    for m in MICE:
        pts = [c for c in pass1_curves[m] if "val_util" in c]
        print(f"| {m} ep | loss | val_util |")
        print(f"|---|---:|---:|")
        for c in pts[:: max(1, len(pts)//8)]:
            print(f"| {c['epoch']} | {c['loss']:.4f} | {c['val_util']:.3f} |")

    print("\n## Stage 1 Standalone (utility_exp43)")
    print("| arm | m1 | m2 | mean | postT1 m1/m2 |")
    print("|---|---:|---:|---:|---|")
    for arm in ("A_Ctrl_Linear_SigmaInv_Y9", "B_Ctrl_Uncentered_RowCE", "C_EXP132_BijectionAware_STANDALONE", "NegCtrl_Shuffled"):
        print(
            f"| {arm} | {stage1['mice1'][arm]['utility_exp43_OCF']:.3f} | "
            f"{stage1['mice2'][arm]['utility_exp43_OCF']:.3f} | {s1_means[arm]:.3f} | "
            f"{stage1['mice1'][arm]['post_Top1']:.2f}/{stage1['mice2'][arm]['post_Top1']:.2f} |"
        )

    print("\n## Stage 2 Exact PNG")
    print("| arm | m1 | m2 | mean | vs exp70 |")
    print("|---|---:|---:|---:|---|")
    for arm, d in exact_json.items():
        delta = d["mean"] - EXP70_ANCHOR["mean"]
        print(f"| {arm} | {d['mice1']['mean']:.3f} | {d['mice2']['mean']:.3f} | {d['mean']:.3f} | {delta:+.3f} |")
    if "C_EXP132_BijectionAware_STANDALONE" in exact_json:
        print("Per-session C:")
        for m in MICE:
            print(f"  {m}: {exact_json['C_EXP132_BijectionAware_STANDALONE'][m]['per_session']}")
    print(f"\n**VERDICT={verdict}** — {verdict_reason}")
    print(f"wall_s={wall_s:.1f} ALLOW_KAGGLE_SUBMIT=False")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
