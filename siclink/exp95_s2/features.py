"""Metric-aligned OCF multi-scale + early-ConvNeXt retinotopic features + zone kernels."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


GRID = 12
ZONE_SIZE = 6  # 6x6 on 12x12
ZONE_STRIDE = 3
N_ZONES = 9  # 3x3 overlapping


def _active_crop(bank: np.ndarray) -> np.ndarray:
    """bank (N,64,64) float/bool → crop [8:56,8:56]."""
    return bank[:, 8:56, 8:56]


def f_ocf_ms(bank_uint8: np.ndarray) -> np.ndarray:
    """Multi-scale OCF directional 2nd-deriv energies + signed EDT → (N, 12*12*D).

    σ∈{1,2,4} × φ∈{0,45,90,135} + signed Euclidean stroke DT on crisp mask.
    Pooled onto 12×12 retinotopic grid over active crop.
    """
    crisp = (bank_uint8 >= 128).astype(np.float32)
    crop = _active_crop(crisp)  # (N,48,48)
    fields = []
    for s in (1, 2, 4):
        gxx = gaussian_filter(crop, (0, s, s), order=(0, 0, 2))
        gyy = gaussian_filter(crop, (0, s, s), order=(0, 2, 0))
        gxy = gaussian_filter(crop, (0, s, s), order=(0, 1, 1))
        for th in np.arange(4) * np.pi / 4:
            c, s_ = np.cos(th), np.sin(th)
            d = c * c * gxx + s_ * s_ * gyy + 2 * s_ * c * gxy
            fields.append(d * d)
    # signed EDT: positive outside stroke, negative inside
    edt = np.zeros_like(crop)
    for i in range(len(crop)):
        m = crop[i] > 0.5
        if m.any() and (~m).any():
            edt[i] = distance_transform_edt(~m) - distance_transform_edt(m)
        elif m.any():
            edt[i] = -distance_transform_edt(m)
        else:
            edt[i] = distance_transform_edt(~m)
    fields.append(edt)
    # pool each field → 12×12
    maps = []
    for f in fields:
        # 48/12 = 4
        p = f.reshape(len(f), GRID, 4, GRID, 4).mean((2, 4))
        maps.append(p)
    # (N, n_fields, 12, 12) → (N, 12, 12, n_fields) flattened per cell or global
    stack = np.stack(maps, 1)  # (N, F, 12, 12)
    return stack.astype(np.float32)


def pool_to_grid(feat_nchw: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Adaptive average pool spatial dims → grid×grid. feat (N,C,H,W)."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(feat_nchw.astype(np.float32))
    t = F.adaptive_avg_pool2d(t, (grid, grid))
    return t.numpy()


def f_convnext_early(bank_uint8: np.ndarray, device: str = "cpu", cache_path: Optional[Path] = None) -> np.ndarray:
    """Early ConvNeXt-Tiny stages → (N, C_sum, 12, 12). BSD-3 ImageNet1K_V1 weights."""
    if cache_path is not None and cache_path.exists():
        return np.load(cache_path)["F"].astype(np.float32)

    import torch
    from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

    weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    model = convnext_tiny(weights=weights).features.eval().to(device)
    # features: 0 stem, 1 stage0, 2 downsample, 3 stage1, ...
    # Use features[0:2] (stem+stage0) and features[0:4] path for stage1
    crisp = (bank_uint8 >= 128).astype(np.float32)
    # resize to 96×96
    import torch.nn.functional as F

    x = torch.from_numpy(crisp)[:, None]  # (N,1,64,64)
    x = F.interpolate(x, size=(96, 96), mode="bilinear", align_corners=False)
    x = x.repeat(1, 3, 1, 1)
    # imagenet normalize
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    x = (x - mean) / std
    outs = []
    with torch.no_grad():
        for start in range(0, len(x), 64):
            xb = x[start : start + 64].to(device)
            h = model[0](xb)
            h1 = model[1](h)  # early stage
            h2 = model[2](h1)
            h3 = model[3](h2)  # next stage
            # pool each to 12×12 and concat channels
            p1 = F.adaptive_avg_pool2d(h1, (GRID, GRID)).cpu().numpy()
            p3 = F.adaptive_avg_pool2d(h3, (GRID, GRID)).cpu().numpy()
            outs.append(np.concatenate([p1, p3], 1))
    Fmap = np.concatenate(outs, 0).astype(np.float32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, F=Fmap, license="BSD-3-Clause", weights="ConvNeXt_Tiny_Weights.IMAGENET1K_V1")
    return Fmap


def zone_slices() -> list[tuple[slice, slice]]:
    out = []
    for i in range(3):
        for j in range(3):
            r0, c0 = i * ZONE_STRIDE, j * ZONE_STRIDE
            out.append((slice(r0, r0 + ZONE_SIZE), slice(c0, c0 + ZONE_SIZE)))
    assert len(out) == N_ZONES
    return out


def flatten_zone(spatial: np.ndarray, sl: tuple[slice, slice]) -> np.ndarray:
    """spatial (N,F,12,12) or (N,C,12,12) → (N, D_zone)."""
    z = spatial[(slice(None), slice(None), sl[0], sl[1])]
    return z.reshape(len(spatial), -1)


def rbf_kernel_pair(F: np.ndarray, ids: np.ndarray, unknown: np.ndarray, lam: float = 1.0) -> dict:
    from siclink.exp28_krr_assign.features import sqdist

    f = (F - F[ids].mean(0)) / (F[ids].std(0) + 1e-6)
    train = f[ids]
    d = sqdist(train, train)
    g = 1 / (2 * np.median(d) + 1e-12)
    tt = np.exp(-g * d).astype("d")
    ct = np.exp(-g * sqdist(f[unknown], train)).astype("d")
    return dict(
        K_tt=tt,
        K_ct=ct,
        K_inv=np.linalg.inv(tt + lam * np.eye(len(tt))),
        lam=lam,
        gamma=float(g),
    )


def blend_kernels(kernels: list[dict], weights: list[float]) -> dict:
    w = np.asarray(weights, float)
    w = w / w.sum()
    tt = sum(wi * k["K_tt"] for wi, k in zip(w, kernels))
    ct = sum(wi * k["K_ct"] for wi, k in zip(w, kernels))
    lam = float(np.mean([k["lam"] for k in kernels]))
    out = dict(K_tt=tt, K_ct=ct, K_inv=np.linalg.inv(tt + lam * np.eye(len(tt))), lam=lam)
    # preserve split-half indices from first kernel that has them (reliability())
    for k in kernels:
        if "HA" in k and "HB" in k:
            out["HA"], out["HB"] = k["HA"], k["HB"]
            break
    return out


def estimate_rf_zones(
    F_spatial: np.ndarray,
    rates: np.ndarray,
    ids_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-unit RF zone from fold-train Ridge/STA on zone-pooled F vs evoked rate.

    F_spatial: (G_all, F, 12, 12) for known+cand (we index by ids_train only)
    rates: (G_train, U) mean evoked 40–160ms firing
    Returns z_u (U,), r2_u (U,).
    """
    from sklearn.linear_model import Ridge

    zones = zone_slices()
    G = len(ids_train)
    # build zone design for train glyphs
    Xz = []
    for sl in zones:
        Xz.append(flatten_zone(F_spatial[ids_train], sl))
    # rates aligned to ids_train rows
    U = rates.shape[1]
    z_u = np.zeros(U, np.int32)
    r2_u = np.zeros(U, np.float64)
    for u in range(U):
        y = rates[:, u]
        if y.std() < 1e-8:
            z_u[u], r2_u[u] = 4, 0.0  # center zone
            continue
        best_z, best_r2 = 4, -1e9
        for zi, X in enumerate(Xz):
            # cheap: correlation of first PC / mean feature
            x = X.mean(1)
            if x.std() < 1e-8:
                continue
            r = float(np.corrcoef(x, y)[0, 1])
            r = 0.0 if not np.isfinite(r) else r
            # Ridge R² on tiny features
            clf = Ridge(alpha=1.0)
            # use 32 random cols if wide
            cols = np.linspace(0, X.shape[1] - 1, num=min(64, X.shape[1]), dtype=int)
            Xs = X[:, cols]
            clf.fit(Xs, y)
            pred = clf.predict(Xs)
            ss_res = ((y - pred) ** 2).sum()
            ss_tot = ((y - y.mean()) ** 2).sum() + 1e-12
            r2 = 1 - ss_res / ss_tot
            score = 0.5 * abs(r) + 0.5 * max(r2, 0)
            if score > best_r2:
                best_r2, best_z = score, zi
        z_u[u] = best_z
        r2_u[u] = max(best_r2, 0.0)
    return z_u, r2_u
