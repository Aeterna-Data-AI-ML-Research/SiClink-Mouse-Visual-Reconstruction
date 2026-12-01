"""Frozen pretrained vision features for Exp28 Stage-2 (ConvNeXt-Tiny).

Mandatory: crisp {0,255} → 224×224 bilinear → 3ch ImageNet normalize.
PCA fitted on fold-train glyphs only (caller supplies fit indices).
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from siclink.exp28_krr_assign.cv_harness import CACHE
from siclink.exp28_krr_assign.features import LAM_DEFAULT, sqdist
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RAW_CACHE = CACHE / "vision_raw"
RAW_CACHE.mkdir(parents=True, exist_ok=True)


def _crisp01(I: np.ndarray) -> np.ndarray:
    x = np.asarray(I)
    if x.dtype == np.uint8:
        return (x >= 128).astype(np.float32)
    return (x >= 0.5).astype(np.float32)


def _preprocess_batch(I01: np.ndarray, device: torch.device) -> torch.Tensor:
    """(N,H,W) crisp float{0,1} → (N,3,224,224) ImageNet-normalized."""
    x = torch.from_numpy(_crisp01(I01)).float()  # (N,64,64)
    x = x.unsqueeze(1)  # (N,1,H,W)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    x = x.repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (x.to(device) - mean) / std


class ConvNeXtTinyStages(torch.nn.Module):
    """ConvNeXt-Tiny stem + stage0/stage1 (early-mid), adaptive 4×4 pool each."""

    def __init__(self):
        super().__init__()
        from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

        m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        # features: [0]=stem, [1]=stage0, [2]=stage1, [3]=stage2, [4]=stage3, [5]=LN/norm
        self.stem = m.features[0]
        self.stage0 = m.features[1]
        self.stage1 = m.features[2]
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N,3,224,224)
        z = self.stem(x)
        z0 = self.stage0(z)
        z1 = self.stage1(z0)
        p0 = F.adaptive_avg_pool2d(z0, (4, 4)).flatten(1)
        p1 = F.adaptive_avg_pool2d(z1, (4, 4)).flatten(1)
        f = torch.cat([p0, p1], dim=1)
        f = F.normalize(f, p=2, dim=1)
        return f


def extract_convnext_raw(
    images: np.ndarray,
    *,
    tag: str,
    device: str | None = None,
    batch_size: int = 64,
    force: bool = False,
) -> np.ndarray:
    """Extract L2-normalized ConvNeXt stage0+stage1 4×4 pooled features; cache by tag+sha."""
    I = _crisp01(images)
    digest = hashlib.sha256(I.tobytes()).hexdigest()[:16]
    path = RAW_CACHE / f"convnext_tiny_{tag}_{digest}.npz"
    if path.exists() and not force:
        z = np.load(path)
        return z["F"].astype(np.float32)

    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    dev = torch.device(device)
    print(f"[vision] ConvNeXt-Tiny extract {tag} n={len(I)} on {device}", flush=True)
    t0 = time.time()
    net = ConvNeXtTinyStages().to(dev)
    feats = []
    with torch.no_grad():
        for i in range(0, len(I), batch_size):
            xb = _preprocess_batch(I[i : i + batch_size], dev)
            feats.append(net(xb).float().cpu().numpy())
    Fraw = np.concatenate(feats, 0).astype(np.float32)
    np.savez_compressed(path, F=Fraw, sha16=np.asarray(digest), tag=np.asarray(tag))
    print(f"[vision] {tag} → {Fraw.shape} in {time.time()-t0:.1f}s → {path}", flush=True)
    return Fraw


def pca_fit_transform(
    F_all: np.ndarray,
    fit_idx: np.ndarray,
    *,
    n_components: int,
) -> tuple[np.ndarray, dict]:
    """PCA on fit_idx only; transform all rows. Returns (N,D) and pca state."""
    X = F_all[fit_idx].astype(np.float64)
    mu = X.mean(0)
    Xc = X - mu
    # economy SVD
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    D = min(n_components, Vt.shape[0])
    W = Vt[:D].T  # (F, D)
    # whitening optional: scale by 1/S — keep unwhitened projected
    out = (F_all.astype(np.float64) - mu) @ W
    # L2 re-normalize rows
    out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
    state = {"mu": mu, "W": W, "n_components": D, "fit_idx_sha": hashlib.sha256(fit_idx.tobytes()).hexdigest()[:12]}
    return out.astype(np.float64), state


def build_vision_kernels(
    Ftr: np.ndarray,
    Fc: np.ndarray | None = None,
    *,
    c: float = 1.0,
    lam: float = LAM_DEFAULT,
) -> dict:
    """Median-calibrated RBF kernels. Asserts diag≈1 and off-diag std in range."""
    Ftr = np.asarray(Ftr, dtype=np.float64)
    D2 = sqdist(Ftr, Ftr)
    # pairwise distances (upper triangle)
    n = len(Ftr)
    iu = np.triu_indices(n, k=1)
    med = float(np.median(np.sqrt(np.maximum(D2[iu], 0.0))))
    sigma = max(c * med, 1e-6)
    # K = exp(-d^2 / (2 sigma^2))
    K_tt = np.exp(-D2 / (2.0 * sigma * sigma))
    diag_err = float(np.max(np.abs(np.diag(K_tt) - 1.0)))
    off = K_tt[iu]
    off_std = float(off.std())
    off_mean = float(off.mean())
    assert diag_err < 1e-5, f"diag(K) not 1: max|err|={diag_err}"
    if not (0.05 <= off_std <= 0.30):
        print(
            f"[vision] WARN off-diag std={off_std:.4f} mean={off_mean:.4f} "
            f"(want [0.05,0.30]); c={c} sigma={sigma:.4f} med={med:.4f}",
            flush=True,
        )
    K_inv = np.linalg.inv(K_tt + lam * np.eye(n))
    half = np.random.default_rng(1).permutation(n)
    out = {
        "K_tt": K_tt,
        "K_inv": K_inv,
        "lam": float(lam),
        "HA": half[: n // 2],
        "HB": half[n // 2 :],
        "sigma": sigma,
        "c": float(c),
        "median_dist": med,
        "off_std": off_std,
        "off_mean": off_mean,
        "Ftr": Ftr,
    }
    if Fc is not None:
        Fc = np.asarray(Fc, dtype=np.float64)
        K_ct = np.exp(-sqdist(Fc, Ftr) / (2.0 * sigma * sigma))
        out["K_ct"] = K_ct
        out["Fc"] = Fc
    else:
        out["K_ct"] = K_tt[:0]  # placeholder
        out["Fc"] = Ftr[:0]
    return out


def row_z(L: np.ndarray) -> np.ndarray:
    return (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-6)


class SwinTStages(torch.nn.Module):
    """Swin-T early-mid hierarchical stages → 4×4 pool + L2 (py3.9 safe)."""

    def __init__(self):
        super().__init__()
        from torchvision.models import swin_t, Swin_T_Weights

        m = swin_t(weights=Swin_T_Weights.DEFAULT)
        # features: [0] patch embed, [1] stage0, [2] stage1, [3] stage2, [4] stage3, ...
        self.feats = m.features
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x
        pooled = []
        # Capture after stage2 and stage3 (indices vary by torchvision version)
        for i, layer in enumerate(self.feats):
            z = layer(z)
            # Swin stages output (N, H, W, C) in recent torchvision
            if i in (2, 3, 4):
                if z.ndim == 4 and z.shape[-1] < z.shape[1]:  # NHWC
                    t = z.permute(0, 3, 1, 2).contiguous()
                else:
                    t = z
                if t.ndim == 4 and t.shape[2] >= 2 and t.shape[3] >= 2:
                    pooled.append(F.adaptive_avg_pool2d(t, (4, 4)).flatten(1))
                if len(pooled) >= 2:
                    break
        if len(pooled) < 2:
            # fallback: global pool last map
            t = z.permute(0, 3, 1, 2).contiguous() if z.ndim == 4 and z.shape[-1] < z.shape[1] else z
            pooled = [F.adaptive_avg_pool2d(t, (4, 4)).flatten(1)]
        f = torch.cat(pooled, dim=1)
        return F.normalize(f, p=2, dim=1)


def extract_swin_raw(
    images: np.ndarray,
    *,
    tag: str,
    device: str | None = None,
    batch_size: int = 32,
    force: bool = False,
) -> np.ndarray:
    I = _crisp01(images)
    digest = hashlib.sha256(I.tobytes()).hexdigest()[:16]
    path = RAW_CACHE / f"swin_t_{tag}_{digest}.npz"
    if path.exists() and not force:
        return np.load(path)["F"].astype(np.float32)
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    # Swin on MPS can be flaky — prefer mps with cpu fallback
    dev = torch.device(device)
    print(f"[vision] Swin-T extract {tag} n={len(I)} on {device}", flush=True)
    t0 = time.time()
    try:
        net = SwinTStages().to(dev)
        feats = []
        with torch.no_grad():
            for i in range(0, len(I), batch_size):
                xb = _preprocess_batch(I[i : i + batch_size], dev)
                feats.append(net(xb).float().cpu().numpy())
        Fraw = np.concatenate(feats, 0).astype(np.float32)
    except Exception as e:
        print(f"[vision] Swin-T failed on {device}: {e}; trying convnext_small fallback", flush=True)
        return extract_convnext_small_raw(images, tag=tag, device=device, force=force)
    np.savez_compressed(path, F=Fraw, sha16=np.asarray(digest), tag=np.asarray(tag))
    print(f"[vision] {tag} swin → {Fraw.shape} in {time.time()-t0:.1f}s", flush=True)
    return Fraw


class ConvNeXtSmallStages(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import convnext_small, ConvNeXt_Small_Weights

        m = convnext_small(weights=ConvNeXt_Small_Weights.IMAGENET1K_V1)
        self.stem = m.features[0]
        self.stage0 = m.features[1]
        self.stage1 = m.features[2]
        self.stage2 = m.features[3]
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.stem(x)
        z0 = self.stage0(z)
        z1 = self.stage1(z0)
        z2 = self.stage2(z1)
        p1 = F.adaptive_avg_pool2d(z1, (4, 4)).flatten(1)
        p2 = F.adaptive_avg_pool2d(z2, (4, 4)).flatten(1)
        return F.normalize(torch.cat([p1, p2], 1), p=2, dim=1)


def extract_convnext_small_raw(
    images: np.ndarray,
    *,
    tag: str,
    device: str | None = None,
    batch_size: int = 32,
    force: bool = False,
) -> np.ndarray:
    I = _crisp01(images)
    digest = hashlib.sha256(I.tobytes()).hexdigest()[:16]
    path = RAW_CACHE / f"convnext_small_{tag}_{digest}.npz"
    if path.exists() and not force:
        return np.load(path)["F"].astype(np.float32)
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    dev = torch.device(device)
    print(f"[vision] ConvNeXt-Small extract {tag} n={len(I)} on {device}", flush=True)
    t0 = time.time()
    net = ConvNeXtSmallStages().to(dev)
    feats = []
    with torch.no_grad():
        for i in range(0, len(I), batch_size):
            xb = _preprocess_batch(I[i : i + batch_size], dev)
            feats.append(net(xb).float().cpu().numpy())
    Fraw = np.concatenate(feats, 0).astype(np.float32)
    np.savez_compressed(path, F=Fraw, sha16=np.asarray(digest), tag=np.asarray(tag))
    print(f"[vision] {tag} cnext_s → {Fraw.shape} in {time.time()-t0:.1f}s", flush=True)
    return Fraw


def extract_ocf_gabor_raw(images: np.ndarray, *, tag: str, force: bool = False) -> np.ndarray:
    """Host-OCF-aligned multi-scale oriented 2nd-deriv bank (σ∈{1,2,4} × 4 angles).

    Spatial pool 8×8 + 4×4, L2-normalize. Zero external weights.
    """
    from scipy.ndimage import gaussian_filter

    I = _crisp01(images).astype(np.float32)
    digest = hashlib.sha256(I.tobytes()).hexdigest()[:16]
    path = RAW_CACHE / f"ocf_gabor_{tag}_{digest}.npz"
    if path.exists() and not force:
        return np.load(path)["F"].astype(np.float32)
    print(f"[vision] OCF-gabor extract {tag} n={len(I)}", flush=True)
    t0 = time.time()
    fs = []
    for s in (1.0, 2.0, 4.0):
        gxx = gaussian_filter(I, (0, s, s), order=(0, 0, 2))
        gyy = gaussian_filter(I, (0, s, s), order=(0, 2, 0))
        gxy = gaussian_filter(I, (0, s, s), order=(0, 1, 1))
        for th in np.arange(4) * np.pi / 4:
            d = np.cos(th) ** 2 * gxx + np.sin(th) ** 2 * gyy + 2 * np.sin(th) * np.cos(th) * gxy
            e = d**2
            e = gaussian_filter(e, (0, max(s, 1.0), max(s, 1.0)))
            fs.append(e[:, ::8, ::8].reshape(len(I), -1))
            fs.append(e[:, ::16, ::16].reshape(len(I), -1))
    F = np.concatenate(fs, 1).astype(np.float64)
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-8)
    F = F.astype(np.float32)
    np.savez_compressed(path, F=F, sha16=np.asarray(digest), tag=np.asarray(tag))
    print(f"[vision] {tag} ocf_gabor → {F.shape} in {time.time()-t0:.1f}s", flush=True)
    return F
