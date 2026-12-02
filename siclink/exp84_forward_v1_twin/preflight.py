"""Step-1 mandatory pre-flight gates for EXP84."""
from __future__ import annotations

import time

import numpy as np
import torch

from siclink.exp84_forward_v1_twin.data import (
    CROP,
    WINDOWS,
    assert_sta_in_crop,
    build_glyph13,
    sta_centers,
    window_counts,
)
from siclink.exp84_forward_v1_twin.loss import gain_invariant_poisson_nll, row_z
from siclink.exp84_forward_v1_twin.model import JointMultiMouseV1Twin, count_trainable
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def smoke_demo(demo_root, device: torch.device, seconds_budget: float = 30.0) -> dict:
    t0 = time.time()
    pics = np.load(demo_root / "train/pictures.npz")["images"]
    # synthetic counts
    G = min(32, len(pics))
    x13 = build_glyph13(pics[:G], device)
    n_u = {"mice1": 16, "mice2": 12}
    n_s = {"mice1": 2, "mice2": 2}
    model = JointMultiMouseV1Twin(n_u, n_s, n_windows=len(WINDOWS)).to(device)
    n_params = count_trainable(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.from_numpy(x13[:8]).to(device)
    y = torch.rand(8, 16, len(WINDOWS), device=device) * 2
    sess = torch.zeros(8, dtype=torch.long, device=device)
    model.train()
    pred = model(x, "mice1", sess)
    loss = gain_invariant_poisson_nll(y, pred)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    elapsed = time.time() - t0
    return {
        "ok": elapsed < seconds_budget and torch.isfinite(loss).item(),
        "seconds": elapsed,
        "loss": float(loss.detach().cpu()),
        "n_params_smoke": n_params,
        "pred_shape": list(pred.shape),
    }


def sta_check(counts, glyph_ids, ink64) -> dict:
    peaks = sta_centers(counts, glyph_ids, ink64)
    info = assert_sta_in_crop(peaks)
    # assert crop constants match protocol
    assert CROP[0] == slice(11, 54) and CROP[1] == slice(15, 53)
    return info


def overfit_signal(
    model: JointMultiMouseV1Twin,
    x13: torch.Tensor,
    y: torch.Tensor,
    sess: torch.Tensor,
    mouse: str,
    *,
    device: torch.device,
    epochs: int = 30,
    hold: float = 0.25,
) -> dict:
    n = len(x13)
    n_hold = max(4, int(n * hold))
    idx = np.random.default_rng(84).permutation(n)
    te, tr = idx[:n_hold], idx[n_hold:]
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    losses = []
    model.train()
    for ep in range(epochs):
        order = np.random.default_rng(84 + ep).permutation(tr)
        ep_loss = 0.0
        bs = min(32, len(tr))
        steps = 0
        for i0 in range(0, len(order), bs):
            b = order[i0 : i0 + bs]
            xb = x13[b].to(device)
            yb = y[b].to(device)
            sb = sess[b].to(device)
            pred = model(xb, mouse, sb)
            loss = gain_invariant_poisson_nll(yb, pred)
            for m in model.mice:
                loss = loss + 0.01 * (model.readouts[m].xy ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.detach().cpu())
            steps += 1
        losses.append(ep_loss / max(steps, 1))
    model.eval()
    with torch.no_grad():
        pred_te = model(x13[te].to(device), mouse, sess[te].to(device)).cpu().numpy()
        y_te = y[te].numpy()
    # held-out repeat correlation across units (flatten time)
    r_units = []
    for u in range(y_te.shape[1]):
        a = y_te[:, u].ravel()
        b = pred_te[:, u].ravel()
        if a.std() < 1e-8 or b.std() < 1e-8:
            continue
        r_units.append(float(np.corrcoef(a, b)[0, 1]))
    r_mean = float(np.nanmean(r_units)) if r_units else 0.0
    decreasing = losses[-1] < losses[0] - 1e-4
    return {
        "ok": decreasing and r_mean > 0.05,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "losses": losses,
        "heldout_r": r_mean,
        "decreasing": decreasing,
    }


def w0_identity_parity(L79: np.ndarray, L84: np.ndarray) -> dict:
    """Fusion w=0 must equal L79 after row_z path (choices identical)."""
    from scipy.optimize import linear_sum_assignment

    def assign(L):
        r, c = linear_sum_assignment(-L)
        a = np.empty(len(L), np.int64)
        a[r] = c
        return a

    Lf0 = (1 - 0.0) * row_z(L79) + 0.0 * row_z(L84)
    d = float(np.max(np.abs(Lf0 - row_z(L79))))
    a0 = assign(Lf0)
    a79 = assign(row_z(L79))
    return {"ok": d < 1e-6 and np.array_equal(a0, a79), "max_abs": d}
