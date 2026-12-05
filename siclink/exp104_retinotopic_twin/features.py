"""Frozen multi-scale Gabor (+ optional ResNet) spatial feature tensor F_img."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def _gabor_kernel(size: int, sigma: float, theta: float, phase: float, freq: float | None = None) -> np.ndarray:
    if freq is None:
        freq = 1.0 / (2.0 * sigma)
    half = size // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    x_t = x * np.cos(theta) + y * np.sin(theta)
    y_t = -x * np.sin(theta) + y * np.cos(theta)
    gauss = np.exp(-0.5 * (x_t**2 + y_t**2) / (sigma**2))
    wave = np.cos(2 * np.pi * freq * x_t + phase)
    k = gauss * wave
    k -= k.mean()
    n = np.linalg.norm(k)
    return (k / n).astype(np.float32) if n > 1e-12 else k.astype(np.float32)


def _downsample_32(img64: np.ndarray) -> np.ndarray:
    """Clean 64→32 average pool."""
    return img64.reshape(img64.shape[0], 32, 2, 32, 2).mean((2, 4)).astype(np.float32)


def build_gabor_branch(crisp64: np.ndarray) -> np.ndarray:
    """crisp64 (G,64,64) → (G,C,32,32) Gabor simple/complex + multi-scale ink."""
    import torch
    import torch.nn.functional as F

    assert crisp64.ndim == 3 and crisp64.shape[1:] == (64, 64)
    G = crisp64.shape[0]
    img32 = _downsample_32(crisp64)
    sigmas = (1.0, 2.0, 4.0, 8.0)
    orients = np.linspace(0, np.pi, 8, endpoint=False)
    # build all kernels at max size with zero-pad for batched conv
    kers_c, kers_s = [], []
    meta = []
    max_k = 31
    for sigma in sigmas:
        ksize = int(min(max_k, max(7, 2 * int(np.ceil(3 * sigma)) + 1)))
        if ksize % 2 == 0:
            ksize += 1
        for theta in orients:
            kc = _gabor_kernel(ksize, sigma, float(theta), 0.0)
            ks = _gabor_kernel(ksize, sigma, float(theta), np.pi / 2)
            # pad to max_k
            pad = (max_k - ksize) // 2
            if pad > 0:
                kc = np.pad(kc, pad)
                ks = np.pad(ks, pad)
            kers_c.append(kc)
            kers_s.append(ks)
            meta.append(sigma)
    Wc = torch.from_numpy(np.stack(kers_c)[:, None]).float()  # N,1,K,K
    Ws = torch.from_numpy(np.stack(kers_s)[:, None]).float()
    built = []
    x = torch.from_numpy(img32[:, None]).float()  # G,1,32,32
    gc_all, gs_all = [], []
    for i0 in range(0, G, 512):
        xb = x[i0 : i0 + 512]
        gc_all.append(F.conv2d(xb, Wc, padding=max_k // 2).numpy())
        gs_all.append(F.conv2d(xb, Ws, padding=max_k // 2).numpy())
    gc = np.concatenate(gc_all, 0)  # G,N,32,32
    gs = np.concatenate(gs_all, 0)
    for j in range(gc.shape[1]):
        g, s = gc[:, j], gs[:, j]
        built.append(np.maximum(g, 0))
        built.append(np.maximum(-g, 0))
        built.append(np.sqrt(g * g + s * s + 1e-6))
    for sigma in sigmas:
        ink = np.stack([gaussian_filter(img32[i], sigma=sigma, mode="nearest") for i in range(G)], 0)
        built.append(ink)
    return np.stack(built, 1).astype(np.float32)


def build_hessian_corner_maps(crisp64: np.ndarray) -> np.ndarray:
    """Fallback spatial maps when ResNet unavailable: Hessian + corner energy @ 32×32."""
    img32 = _downsample_32(crisp64)
    G = len(img32)
    out = []
    for sigma in (1.0, 2.0, 4.0):
        Ixx = np.empty_like(img32)
        Iyy = np.empty_like(img32)
        Ixy = np.empty_like(img32)
        for i in range(G):
            sm = gaussian_filter(img32[i], sigma=sigma, mode="nearest")
            gy, gx = np.gradient(sm)
            Ixx[i] = gaussian_filter(gx * gx, sigma=sigma, mode="nearest")
            Iyy[i] = gaussian_filter(gy * gy, sigma=sigma, mode="nearest")
            Ixy[i] = gaussian_filter(gx * gy, sigma=sigma, mode="nearest")
        det = Ixx * Iyy - Ixy * Ixy
        trace = Ixx + Iyy
        out.extend([Ixx, Iyy, Ixy, det, trace, np.maximum(det - 0.05 * trace * trace, 0)])
    return np.stack(out, 1).astype(np.float32)


def try_resnet_branch(crisp64: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Extract ResNet18 layer1/layer2 → 32×32, PCA to 64+64 on train glyphs. Never mock."""
    try:
        import torch
        import torch.nn.functional as F
        from torchvision.models import resnet18, ResNet18_Weights
    except Exception as ex:
        return None, f"UNAVAILABLE:import ({type(ex).__name__}: {ex})"

    try:
        weights = ResNet18_Weights.DEFAULT
        net = resnet18(weights=weights)
    except Exception as ex:
        return None, f"UNAVAILABLE:weights ({type(ex).__name__}: {ex})"

    net.eval()
    # hooks
    feats = {}

    def hook(name):
        def _h(_m, _i, o):
            feats[name] = o.detach()

        return _h

    net.layer1.register_forward_hook(hook("l1"))
    net.layer2.register_forward_hook(hook("l2"))
    device = torch.device("cpu")
    net = net.to(device)

    G = len(crisp64)
    l1_all = np.empty((G, 64, 32, 32), np.float32)
    l2_all = np.empty((G, 128, 32, 32), np.float32)
    with torch.no_grad():
        for i in range(0, G, 64):
            block = crisp64[i : i + 64]
            x = torch.from_numpy(block).float().unsqueeze(1).repeat(1, 3, 1, 1)
            # ImageNet norm-ish
            x = (x - 0.45) / 0.25
            _ = net(x.to(device))
            l1 = F.interpolate(feats["l1"], size=(32, 32), mode="bilinear", align_corners=False)
            l2 = F.interpolate(feats["l2"], size=(32, 32), mode="bilinear", align_corners=False)
            l1_all[i : i + len(block)] = l1.cpu().numpy()
            l2_all[i : i + len(block)] = l2.cpu().numpy()

    def pca_channels(F: np.ndarray, n_out: int, tr: np.ndarray) -> np.ndarray:
        # F: G,C,H,W — flatten spatial mean for PCA basis on train, project all
        G_, C, H, W = F.shape
        Xtr = F[tr].transpose(0, 2, 3, 1).reshape(-1, C)
        mu = Xtr.mean(0)
        Xc = Xtr - mu
        # economy via cov C×C
        cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
        evals, evecs = np.linalg.eigh(cov)
        basis = evecs[:, -n_out:][:, ::-1]  # C,n_out
        out = np.empty((G_, n_out, H, W), np.float32)
        for i in range(G_):
            flat = (F[i].reshape(C, -1).T - mu) @ basis  # HW,n_out
            out[i] = flat.T.reshape(n_out, H, W)
        return out

    p1 = pca_channels(l1_all, 64, train_idx)
    p2 = pca_channels(l2_all, 64, train_idx)
    return np.concatenate([p1, p2], 1), "LOADED"


def standardize_train(F: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel standardize using train glyphs only (mean/std over G,H,W)."""
    tr = F[train_idx]
    mu = tr.mean(axis=(0, 2, 3), keepdims=True)
    sd = tr.std(axis=(0, 2, 3), keepdims=True)
    sd = np.maximum(sd, 1e-4)
    return ((F - mu) / sd).astype(np.float32), mu.squeeze(), sd.squeeze()


def build_F_img(
    crisp64: np.ndarray,
    train_idx: np.ndarray,
    cache_path=None,
    want_pretrained: bool = True,
) -> dict:
    """Return dict with gabor_only and gabor_plus tensors + branch_b status."""
    if cache_path is not None and cache_path.exists():
        z = np.load(cache_path)
        return {
            "gabor_only": z["gabor_only"],
            "gabor_plus": z["gabor_plus"],
            "branch_b": str(z["branch_b"]),
        }

    print("[e104] building Gabor branch…", flush=True)
    Fg = build_gabor_branch(crisp64)
    # PCA Gabor to 64 ch on train for param budget
    G, C, H, W = Fg.shape
    Xtr = Fg[train_idx].transpose(0, 2, 3, 1).reshape(-1, C)
    mu = Xtr.mean(0)
    cov = ((Xtr - mu).T @ (Xtr - mu)) / max(len(Xtr) - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    basis = evecs[:, -64:][:, ::-1]
    Fg64 = np.empty((G, 64, H, W), np.float32)
    for i in range(G):
        flat = (Fg[i].reshape(C, -1).T - mu) @ basis
        Fg64[i] = flat.T.reshape(64, H, W)
    Fg64, _, _ = standardize_train(Fg64, train_idx)

    branch_b = "UNAVAILABLE"
    Fplus = Fg64
    if want_pretrained:
        print("[e104] trying ResNet18 Branch B…", flush=True)
        Fres, branch_b = try_resnet_branch(crisp64, train_idx)
        if Fres is None:
            print(f"[e104] Branch B {branch_b}; using Hessian/corner maps", flush=True)
            Fres = build_hessian_corner_maps(crisp64)
            # PCA hessian to 64
            Ch = Fres.shape[1]
            Xtr = Fres[train_idx].transpose(0, 2, 3, 1).reshape(-1, Ch)
            mu = Xtr.mean(0)
            cov = ((Xtr - mu).T @ (Xtr - mu)) / max(len(Xtr) - 1, 1)
            evals, evecs = np.linalg.eigh(cov)
            basis = evecs[:, -64:][:, ::-1]
            Fh = np.empty((G, 64, H, W), np.float32)
            for i in range(G):
                flat = (Fres[i].reshape(Ch, -1).T - mu) @ basis
                Fh[i] = flat.T.reshape(64, H, W)
            Fh, _, _ = standardize_train(Fh, train_idx)
            Fplus = np.concatenate([Fg64, Fh], 1)
            branch_b = f"HESSIAN_FALLBACK ({branch_b})"
        else:
            Fres, _, _ = standardize_train(Fres, train_idx)
            Fplus = np.concatenate([Fg64, Fres], 1)
            print(f"[e104] Branch B LOADED Fplus={Fplus.shape}", flush=True)

    out = {"gabor_only": Fg64, "gabor_plus": Fplus.astype(np.float32), "branch_b": branch_b}
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, gabor_only=Fg64, gabor_plus=out["gabor_plus"], branch_b=np.array(branch_b))
    return out
