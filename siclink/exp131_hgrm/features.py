"""13-channel oriented-contour visual input + unsigned-peak STA init."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, zoom


def build_13ch(crisp01: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    crisp01 (G,64,64) float in {0,1}.
    Returns X (G,13,64,64) with ch1..12 standardized on train_idx only.
    """
    G = len(crisp01)
    bank = crisp01.astype(np.float32)
    ch0 = bank[:, None]
    maps = []
    for sig in (1.0, 2.0, 4.0):
        xx = gaussian_filter(bank, (0, sig, sig), order=(0, 2, 0))
        xy = gaussian_filter(bank, (0, sig, sig), order=(0, 1, 1))
        yy = gaussian_filter(bank, (0, sig, sig), order=(0, 0, 2))
        for ang in (0.0, 45.0, 90.0, 135.0):
            a = np.deg2rad(ang)
            c, s = np.cos(a), np.sin(a)
            v = c * c * xx + 2 * s * c * xy + s * s * yy
            # edge energy
            maps.append(np.abs(v).astype(np.float32))
    Xc = np.stack(maps, 1)  # G,12,64,64
    mu = Xc[train_idx].mean(axis=(0, 2, 3), keepdims=True)
    sd = np.maximum(Xc[train_idx].std(axis=(0, 2, 3), keepdims=True), 1e-4)
    Xc = ((Xc - mu) / sd).astype(np.float32)
    X = np.concatenate([ch0, Xc], 1)
    assert X.shape == (G, 13, 64, 64)
    return X, dict(mu=mu.squeeze(), sd=sd.squeeze())


def edge_energy_16(crisp01: np.ndarray) -> np.ndarray:
    """(G,16,16) ink + Sobel-ish edge energy for STA."""
    bank = crisp01.astype(np.float32)
    gx = gaussian_filter(bank, (0, 1.0, 1.0), order=(0, 1, 0))
    gy = gaussian_filter(bank, (0, 1.0, 1.0), order=(0, 0, 1))
    e = np.sqrt(gx * gx + gy * gy) + bank
    # 64→16
    return zoom(e, (1.0, 0.25, 0.25), order=1).astype(np.float32)


def sta_xy(
    stim16: np.ndarray,
    Y_UT: np.ndarray,
    train_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Unsigned-peak STA: argmax_{r,c} max_t |corr(stim, Y_{u,t})|.
    Search restricted to 16×16 cells whose 64px footprint intersects active box [11:54,15:53].
    stim16 (G,16,16), Y_UT (G,U,9) → x,y in [-1,1] for each unit.
    """
    S = stim16[train_idx].reshape(len(train_idx), -1).astype(np.float64)  # N,256
    S = S - S.mean(0)
    Sn = S / (np.linalg.norm(S, axis=0, keepdims=True) + 1e-8)
    Y = Y_UT[train_idx].astype(np.float64)  # N,U,9
    U = Y.shape[1]
    xs = np.zeros(U, np.float64)
    ys = np.zeros(U, np.float64)
    yy, xx = np.mgrid[0:16, 0:16]
    # 16×16 cell → approx 64px center
    r64 = yy * 4 + 2
    c64 = xx * 4 + 2
    active = (r64 >= 11) & (r64 < 54) & (c64 >= 15) & (c64 < 53)
    active_flat = active.reshape(-1)
    assert active_flat.sum() >= 50, int(active_flat.sum())
    xn = (xx + 0.5) / 16.0 * 2 - 1
    yn = (yy + 0.5) / 16.0 * 2 - 1
    for u in range(U):
        best, br, bc = -1.0, 8, 8
        for t in range(9):
            yt = Y[:, u, t]
            yt = yt - yt.mean()
            ynrm = yt / (np.linalg.norm(yt) + 1e-8)
            corr = np.abs(Sn.T @ ynrm)  # 256
            corr = np.where(active_flat, corr, -1.0)
            k = int(np.argmax(corr))
            v = float(corr[k])
            if v > best:
                best = v
                br, bc = k // 16, k % 16
        xs[u] = xn[br, bc]
        ys[u] = yn[br, bc]
    assert np.isfinite(xs).all() and np.isfinite(ys).all()
    return xs.astype(np.float32), ys.astype(np.float32)


def frac_inside_active_box(x: np.ndarray, y: np.ndarray) -> float:
    """Active glyph box [11:54, 15:53] in 64px → normalized [-1,1]."""
    # pixel p → (p+0.5)/64*2-1
    def p2n(p):
        return (p + 0.5) / 64.0 * 2 - 1

    x0, x1 = p2n(15), p2n(53)  # cols
    y0, y1 = p2n(11), p2n(54)  # rows
    # x is horizontal, y vertical
    inside = (x >= min(x0, x1)) & (x <= max(x0, x1)) & (y >= min(y0, y1)) & (y <= max(y0, y1))
    return float(inside.mean())
