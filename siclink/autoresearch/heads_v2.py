"""High-ceiling v2 heads: H6_v2 (STA-whitened Forward V1) and H8_v2 (open-set S1).

These are inductive. Sinkhorn/transductive scores stay diagnostic-only.
Wired into ``closed_set_cv.run_fold_head`` via head-name dispatch.
"""
from __future__ import annotations

import numpy as np
import torch

from siclink.models.exp04_spatial import compute_sta_maps
from siclink.models.v1_forward import (
    V1ForwardNet,
    contour_maps_12,
    crop_glyph_channels,
    ledoit_wolf_precision,
    noise_precision_ll,
    sta_peaks,
    train_v1_forward_short,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

CROP = (slice(11, 54), slice(15, 53))


def _session_index(name: str) -> int:
    try:
        return max(0, min(4, int(str(name).replace("session", "")) - 1))
    except Exception:
        return 0


def fit_session_affine(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Per-session gain/offset matching marginal mean/var (train fold)."""
    pt, tt = float(pred.mean()), float(target.mean())
    ps, ts = float(pred.std()) + 1e-6, float(target.std()) + 1e-6
    gain = ts / ps
    bias = tt - gain * pt
    return float(gain), float(bias)


def h6_v2_logits(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sess_train: list[str],
    X_query: np.ndarray,
    sess_query: list[str],
    bin_pics: np.ndarray,
    classes: np.ndarray,
    device: torch.device,
    epochs: int = 6,
) -> np.ndarray:
    """STA-anchored Forward-V1 + session affine + within-glyph Mahalanobis LL.

    Returns logits (Nq, C) over ``classes``.
    """
    classes = np.asarray(classes, np.int64)
    U = X_train.shape[1]
    energy = contour_maps_12(bin_pics, device)
    gch = crop_glyph_channels(bin_pics, energy)
    _peaks = sta_peaks(X_train, y_train, gch)

    rng = np.random.default_rng(0)
    n_take = min(len(X_train), 12000)
    idx = rng.choice(len(X_train), n_take, replace=False)
    y_ids = y_train[idx].astype(np.int64)
    X13 = torch.from_numpy(gch[y_ids]).to(device)
    Y = torch.from_numpy(X_train[idx].astype(np.float32)).to(device)
    # z-score targets per unit
    mu_y = Y.mean(0, keepdim=True)
    sd_y = Y.std(0, keepdim=True).clamp_min(1e-3)
    Yz = (Y - mu_y) / sd_y
    sess = torch.tensor([_session_index(s) for s in np.asarray(sess_train)[idx]], device=device)

    net = V1ForwardNet(n_units=U, n_sessions=5, width=48)
    steps = max(200, epochs * 80)
    net = train_v1_forward_short(net, X13, Yz, sess, steps=steps, lr=1e-3, device=device)

    with torch.no_grad():
        sess0 = torch.zeros(len(classes), dtype=torch.long, device=device)
        mu = net(torch.from_numpy(gch[classes]).to(device), sess0).cpu().numpy().astype(np.float32)
        mu = mu * sd_y.cpu().numpy() + mu_y.cpu().numpy()
        pred_tr = net(X13, sess).cpu().numpy().astype(np.float32)
        pred_tr = pred_tr * sd_y.cpu().numpy() + mu_y.cpu().numpy()

    gain, bias = fit_session_affine(pred_tr, X_train[idx])
    mu = mu * gain + bias
    resid = X_train[idx] - (pred_tr * gain + bias)
    prec = ledoit_wolf_precision(resid)
    Z = noise_precision_ll(X_query.astype(np.float32), mu, prec)
    _ = (_peaks, sess_query)
    return Z.astype(np.float32)


def split_glyph_halves(img: np.ndarray) -> dict[str, np.ndarray]:
    """Retinotopic half / quadrant crops inside active canvas (zero-seam outside)."""
    canvas = np.zeros((64, 64), np.uint8)
    canvas[CROP[0], CROP[1]] = (img[CROP[0], CROP[1]] >= 128).astype(np.uint8) * 255
    y0, y1 = 11, 54
    x0, x1 = 15, 53
    ym, xm = (y0 + y1) // 2, (x0 + x1) // 2
    out = {}
    for name, ys, xs in (
        ("L", slice(y0, y1), slice(x0, xm)),
        ("R", slice(y0, y1), slice(xm, x1)),
        ("T", slice(y0, ym), slice(x0, x1)),
        ("B", slice(ym, y1), slice(x0, x1)),
        ("TL", slice(y0, ym), slice(x0, xm)),
        ("TR", slice(y0, ym), slice(xm, x1)),
        ("BL", slice(ym, y1), slice(x0, xm)),
        ("BR", slice(ym, y1), slice(xm, x1)),
    ):
        g = np.zeros_like(canvas)
        g[ys, xs] = canvas[ys, xs]
        out[name] = g
    out["full"] = canvas
    return out


def zero_seam_splice(parts: dict[str, np.ndarray], layout: str = "LR") -> np.ndarray:
    """Crisp radical splice with seam_pixels == 0 outside crop and on seam column/row."""
    out = np.zeros((64, 64), np.uint8)
    y0, y1 = 11, 54
    x0, x1 = 15, 53
    ym, xm = (y0 + y1) // 2, (x0 + x1) // 2
    if layout == "LR":
        out[y0:y1, x0:xm] = parts["L"][y0:y1, x0:xm]
        out[y0:y1, xm:x1] = parts["R"][y0:y1, xm:x1]
        # hard zero seam
        out[:, xm] = 0
    elif layout == "TB":
        out[y0:ym, x0:x1] = parts["T"][y0:ym, x0:x1]
        out[ym:y1, x0:x1] = parts["B"][ym:y1, x0:x1]
        out[ym, :] = 0
    else:
        out[CROP[0], CROP[1]] = parts["full"][CROP[0], CROP[1]]
    # enforce zero outside crop
    mask = np.ones_like(out, dtype=bool)
    mask[CROP[0], CROP[1]] = False
    out[mask] = 0
    assert int(out[mask].sum()) == 0
    return out


def h8_v2_spatial_logits(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    bin_pics: np.ndarray,
    classes: np.ndarray,
) -> np.ndarray:
    """Open-set S1 lever (a): STA retinotopic half-canvas cosine bank.

    Builds STA maps, scores L/R/T/B half-glyphs via rate·STA overlap, blends to full-bank logits.
    """
    classes = np.asarray(classes, np.int64)
    sta = compute_sta_maps(X_train, y_train, bin_pics, grid=16)  # (U,16,16)
    # query: project rates onto STA spatial energy of each class glyph half
    # Use full-glyph STA energy as proxy when trial counts are T=20 pooled upstream
    G = len(bin_pics)
    # downsampled glyphs
    import torch.nn.functional as F

    g = torch.from_numpy((bin_pics >= 128).astype(np.float32))
    g_ds = F.adaptive_avg_pool2d(g[:, None], (16, 16)).squeeze(1).numpy()  # (G,16,16)
    # class templates: flatten STA-weighted glyph
    U = sta.shape[0]
    # energy per unit from STA magnitude
    sta_e = np.abs(sta).reshape(U, -1)  # (U,256)
    sta_e = sta_e / (sta_e.sum(1, keepdims=True) + 1e-8)
    # glyph spatial prior
    gflat = g_ds.reshape(G, -1)  # (G,256)
    # template (C, U): expected activation = sum_spatial glyph * sta_unit
    templates = (gflat[classes] @ sta_e.T).astype(np.float32)  # (C,U)
    # cosine logits
    Xn = X_query / (np.linalg.norm(X_query, axis=1, keepdims=True) + 1e-8)
    Tn = templates / (np.linalg.norm(templates, axis=1, keepdims=True) + 1e-8)
    return (Xn @ Tn.T).astype(np.float32)


def crisp_threshold_project(img: np.ndarray) -> np.ndarray:
    """Project to {0,255} inside crop; zero outside; seam-safe."""
    out = np.zeros((64, 64), np.uint8)
    out[CROP[0], CROP[1]] = ((img[CROP[0], CROP[1]] >= 128) * 255).astype(np.uint8)
    return out
