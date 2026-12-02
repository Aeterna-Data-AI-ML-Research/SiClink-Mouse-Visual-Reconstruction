"""EXP84_v4 training: vectorized sessions, InfoNCE ablation, sanity tests."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from siclink.exp84_forward_v1_twin.v4_data import H_C, N_WINDOWS, W_C, build_glyph16, sta_centers_yx_crop, window_counts
from siclink.exp84_forward_v1_twin.v4_loss import (
    gain_invariant_poisson_ll_np,
    gain_invariant_poisson_nll,
    rf_regularizer,
    row_infonce_poisson,
)
from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def make_glyph_folds(train_ids: np.ndarray, n_folds: int = 5, seed: int = 84) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.asarray(train_ids))
    return [np.array(c, np.int64) for c in np.array_split(ids, n_folds)]


def empiric_base_rates(counts_by_sess: list[np.ndarray], fit_ids: np.ndarray) -> np.ndarray:
    return np.stack([c[fit_ids].mean(0) for c in counts_by_sess], 0).astype(np.float32)


def test_v4_sanity(
    *,
    model: JointTwinV4,
    g16: np.ndarray,
    mouse_data: dict,
    fit_ids: np.ndarray,
    hold_ids: np.ndarray,
    f0: np.ndarray,
    f4: np.ndarray,
    f5: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Mandatory 5 unit tests before any training epoch."""
    results = {}
    model = model.to(device)

    # 5. Strict split disjointness
    sets = [set(fit_ids.tolist()), set(hold_ids.tolist()), set(f0.tolist()), set(f4.tolist()), set(f5.tolist())]
    names = ["fit", "hold", "f0", "f4", "f5"]
    ok_split = True
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if sets[i] & sets[j]:
                ok_split = False
    results["split_disjoint"] = ok_split
    assert ok_split, "splits not disjoint"

    mouse = next(iter(mouse_data))
    bg = fit_ids[:8]
    xb = torch.from_numpy(g16[bg]).to(device)
    feat = model.encode(xb)
    # Hit ALL sessions so every per-session readout gets grad
    loss = xb.new_zeros(())
    counts0 = mouse_data[mouse]["counts"]
    for si in range(model.n_sessions[mouse]):
        yb = torch.from_numpy(counts0[si][bg]).to(device)
        rates = model.rates_from_feat(feat, mouse, torch.full((len(bg),), si, dtype=torch.long, device=device))
        loss = loss + gain_invariant_poisson_nll(yb, rates)
    # also touch second mouse briefly
    mouse2 = [m for m in mouse_data if m != mouse]
    if mouse2:
        m2 = mouse2[0]
        y2 = torch.from_numpy(mouse_data[m2]["counts"][0][bg]).to(device)
        loss = loss + gain_invariant_poisson_nll(
            y2, model.rates_from_feat(feat, m2, torch.zeros(len(bg), dtype=torch.long, device=device))
        )
    model.zero_grad(set_to_none=True)
    loss.backward()

    # 1. Gradient flow — core + every readout that was in the graph
    bad = []
    for n, p in model.named_parameters():
        if not p.requires_grad or "log_mu_base" in n:
            continue
        # session readouts for mice2 sessions 1..3 unused in this probe — only require core + used
        if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max()) <= 0:
            bad.append(n)
    # Allow unused session readouts (not in this probe graph) — require core + mice1 all sess + mice2.0
    allow_prefix = []
    for m in mouse_data:
        ns = model.n_sessions[m]
        if m == mouse:
            continue
        for si in range(1, ns):
            allow_prefix.append(f"readouts.{m}.{si}.")
    bad = [n for n in bad if not any(n.startswith(p) for p in allow_prefix)]
    results["grad_flow"] = len(bad) == 0
    results["grad_bad"] = bad[:10]
    assert results["grad_flow"], f"no grad: {bad[:10]}"

    # 2. Exact coordinate alignment (stem AvgPool2d(2) only)
    impulse = torch.zeros(1, g16.shape[1], H_C, W_C, device=device)
    y_pix, x_pix = 20, 30
    impulse[0, :, y_pix, x_pix] = 1.0
    with torch.no_grad():
        h = model.core.stem(impulse)  # (1,C,Hc/2,Wc/2)
        eng = h[0].pow(2).sum(0).cpu().numpy()
        py, px = np.unravel_index(int(np.argmax(eng)), eng.shape)
        ey, ex = y_pix / 2.0, x_pix / 2.0
        dist = float(((py - ey) ** 2 + (px - ex) ** 2) ** 0.5)
    results["coord_align_dist"] = dist
    results["coord_align"] = dist < 0.6
    assert results["coord_align"], f"align dist={dist}"

    # 3. Step-0 calibration
    with torch.no_grad():
        rates = model.rates_all_sessions(model.encode(xb), mouse)  # S,B,U,W
        empiric = torch.from_numpy(mouse_data[mouse]["base"]).to(device)  # S,U,W
        pred_m = rates.mean(1)  # S,U,W
        ratio = float((pred_m.mean() / (empiric.mean() + 1e-8)).cpu())
        std_ok = float(rates.std(1).mean().cpu()) > 1e-4
    results["step0_ratio"] = ratio
    results["step0_std"] = float(rates.std(1).mean().cpu())
    results["step0_cal"] = (0.9 <= ratio <= 1.1) and std_ok
    assert results["step0_cal"], results

    # 4. Row-wise LL matmul parity (torch M vs numpy identical formula)
    with torch.no_grad():
        yb = torch.from_numpy(counts0[0][bg]).to(device)
        pred = model.rates_from_feat(
            model.encode(xb), mouse, torch.zeros(len(bg), dtype=torch.long, device=device)
        )
        c_np = yb.cpu().numpy()
        r_np = pred.detach().cpu().numpy()
        B, U, Ww = yb.shape
        Yr = yb.reshape(B, -1)
        Mur = pred.reshape(B, -1)
        Sy = Yr.sum(1)
        Smu = Mur.sum(1)
        R = float(U * Ww)
        M = (Yr @ torch.log(Mur.clamp_min(1e-6)).T - Sy[:, None] * torch.log(Smu[None].clamp_min(1e-6))) / R
        Mc = (M - M[:, :1]).cpu().numpy()
        Yr_n = c_np.reshape(B, -1)
        Mur_n = np.maximum(r_np.reshape(B, -1), 1e-4)
        Sy_n = Yr_n.sum(1)
        Smu_n = Mur_n.sum(1)
        Mn = (Yr_n @ np.log(Mur_n).T - Sy_n[:, None] * np.log(Smu_n)[None]) / R
        Mc_n = Mn - Mn[:, :1]
        err = float(np.max(np.abs(Mc - Mc_n)))
    results["ll_matmul_err"] = err
    results["ll_matmul"] = err < 1e-4
    assert results["ll_matmul"], err

    results["ok"] = all(
        [
            results["grad_flow"],
            results["coord_align"],
            results["step0_cal"],
            results["ll_matmul"],
            results["split_disjoint"],
        ]
    )
    return results


def train_fold(
    model: JointTwinV4,
    *,
    g16_dev: torch.Tensor,
    mouse_data_dev: dict,
    fit_ids: np.ndarray,
    device: torch.device,
    epochs: int = 40,
    bs: int = 32,
    lr_core: float = 1e-3,
    lr_readout: float = 3e-3,
    lambda_nce: float = 0.0,
    freeze_base_epochs: int = 5,
    seed: int = 84,
    tau_nce: float = 0.1,
) -> dict:
    model = model.to(device)
    core_params = list(model.core.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("core.")]
    opt = torch.optim.AdamW(
        [
            {"params": core_params, "lr": lr_core},
            {"params": other, "lr": lr_readout},
        ],
        weight_decay=1e-4,
    )
    warmup = 5
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs - warmup, 1))
    rng = np.random.default_rng(seed)
    history = []
    t0 = time.time()
    gids = np.asarray(fit_ids, np.int64)

    for ep in range(epochs):
        model.train()
        model.freeze_base(ep < freeze_base_epochs)
        order = rng.permutation(len(gids))
        ep_loss, steps = 0.0, 0
        for i0 in range(0, len(order), bs):
            b_local = order[i0 : i0 + bs]
            bg = torch.from_numpy(gids[b_local]).to(device)
            xb = g16_dev[bg]
            feat = model.encode(xb)
            loss = xb.new_zeros(())
            n_terms = 0
            for mouse, md in mouse_data_dev.items():
                # counts: (S, G, U, W) on device
                rates = model.rates_all_sessions(feat, mouse)  # S,B,U,W
                y = md["counts"][:, bg]  # S,B,U,W
                rel = md["rel"]
                for si in range(rates.shape[0]):
                    loss = loss + gain_invariant_poisson_nll(y[si], rates[si], reliability=rel)
                    if lambda_nce > 0 and len(bg) >= 4:
                        loss = loss + lambda_nce * row_infonce_poisson(
                            y[si], rates[si], reliability=rel, tau=tau_nce
                        )
                    n_terms += 1
                for ro in model.readouts[mouse]:
                    loss = loss + rf_regularizer(ro.xy, ro.log_sig, scale=0.01)
            loss = loss / max(n_terms, 1) + 1e-4 * model.core.stem_laplacian()
            if not bool(torch.isfinite(loss).item()):
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.detach().item())
            steps += 1
        if ep >= warmup:
            sched.step()
        mean_loss = ep_loss / max(steps, 1)
        history.append(mean_loss)
        if ep % 5 == 0 or ep == epochs - 1:
            print(
                f"[v4] ep={ep} loss={mean_loss:.4f} wall={time.time()-t0:.0f}s steps={steps}",
                flush=True,
            )
        # fail-fast
        if ep == 4:
            model.eval()
            with torch.no_grad():
                probe = g16_dev[torch.from_numpy(gids[:64]).to(device)]
                r = model.rates_all_sessions(model.encode(probe), next(iter(mouse_data_dev)))
                std = float(r.std(1).mean().cpu())
            if std < 1e-3:
                print(f"[v4] FAILFAST std={std}", flush=True)
                return {"history": history, "wall_s": time.time() - t0, "failed": True, "fail_std": std}
    return {"history": history, "wall_s": time.time() - t0, "loss_last": history[-1], "failed": False}


@torch.no_grad()
def predict_rates_bag(
    models: list[JointTwinV4],
    g16: np.ndarray | torch.Tensor,
    mouse: str,
    session_idx: int,
    device: torch.device,
    bs: int = 64,
) -> np.ndarray:
    outs = []
    if isinstance(g16, np.ndarray):
        g_all = torch.from_numpy(g16)
    else:
        g_all = g16.cpu()
    for m in models:
        m = m.to(device).eval()
        parts = []
        for i0 in range(0, len(g_all), bs):
            xb = g_all[i0 : i0 + bs].to(device)
            feat = m.encode(xb)
            sb = torch.full((len(xb),), session_idx, dtype=torch.long, device=device)
            parts.append(m.rates_from_feat(feat, mouse, sb).float().cpu().numpy())
        outs.append(np.concatenate(parts, 0))
    return np.mean(outs, 0).astype(np.float32)


def holdout_metrics(
    model: JointTwinV4,
    g16_dev: torch.Tensor,
    mouse_data_dev: dict,
    hold_ids: np.ndarray,
    device: torch.device,
) -> dict:
    """Unit r + closed-set Top-1 on hold glyphs (per session mean)."""
    model = model.to(device).eval()
    gids = torch.from_numpy(np.asarray(hold_ids)).to(device)
    out = {}
    with torch.no_grad():
        feat = model.encode(g16_dev[gids])
        for mouse, md in mouse_data_dev.items():
            rates = model.rates_all_sessions(feat, mouse)  # S,H,U,W
            y = md["counts"][:, gids]  # S,H,U,W
            # unit r pooled over sessions/windows
            P = rates.mean(0).mean(-1).cpu().numpy()  # H,U
            O = y.mean(0).mean(-1).cpu().numpy()
            rs = []
            for u in range(P.shape[1]):
                if P[:, u].std() < 1e-8 or O[:, u].std() < 1e-8:
                    continue
                rs.append(float(np.corrcoef(P[:, u], O[:, u])[0, 1]))
            r_mean = float(np.nanmean(rs)) if rs else 0.0
            # 340-way if hold >= 64: use session0 LL among hold as candidates
            H = len(hold_ids)
            top1s = []
            for si in range(rates.shape[0]):
                L = gain_invariant_poisson_ll_np(
                    y[si].cpu().numpy(), rates[si].cpu().numpy(), md["rel"].cpu().numpy()
                )
                top1s.append(float((L.argmax(1) == np.arange(H)).mean() * 100))
            out[mouse] = {"unit_r": r_mean, "top1_argmax_hold": float(np.mean(top1s)), "n_hold": H}
    out["unit_r_mean"] = float(np.mean([out[m]["unit_r"] for m in mouse_data_dev]))
    out["top1_mean"] = float(np.mean([out[m]["top1_argmax_hold"] for m in mouse_data_dev]))
    return out
