"""Clean-room visual feature tensors for standalone glyph kernels."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def _gabor_kernel(size: int, sigma: float, theta: float, phase: float) -> np.ndarray:
    freq = 1.0 / (2.0 * sigma)
    half = size // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    x_t = x * np.cos(theta) + y * np.sin(theta)
    y_t = -x * np.sin(theta) + y * np.cos(theta)
    k = np.exp(-0.5 * (x_t**2 + y_t**2) / (sigma**2)) * np.cos(2 * np.pi * freq * x_t + phase)
    k -= k.mean()
    n = np.linalg.norm(k)
    return (k / n).astype(np.float32) if n > 1e-12 else k.astype(np.float32)


def features_k1_gabor_dist_ocf(crisp64: np.ndarray) -> np.ndarray:
    """Multi-scale Gabor + signed distance + oriented 2nd-deriv OCF energies → (G, D)."""
    import torch
    import torch.nn.functional as F

    assert crisp64.shape[1:] == (64, 64)
    G = len(crisp64)
    img = crisp64.astype(np.float32)
    img32 = img.reshape(G, 32, 2, 32, 2).mean((2, 4))
    img16 = img32.reshape(G, 16, 2, 16, 2).mean((2, 4))
    img8 = img16.reshape(G, 8, 2, 8, 2).mean((2, 4))

    sigmas = (1.0, 2.0, 4.0, 8.0)
    orients = np.linspace(0, np.pi, 8, endpoint=False)
    max_k = 31
    kers_c, kers_s = [], []
    for sigma in sigmas:
        ksize = int(min(max_k, max(7, 2 * int(np.ceil(3 * sigma)) + 1)))
        if ksize % 2 == 0:
            ksize += 1
        pad = (max_k - ksize) // 2
        for theta in orients:
            kc = _gabor_kernel(ksize, sigma, float(theta), 0.0)
            ks = _gabor_kernel(ksize, sigma, float(theta), np.pi / 2)
            if pad:
                kc, ks = np.pad(kc, pad), np.pad(ks, pad)
            kers_c.append(kc)
            kers_s.append(ks)
    Wc = torch.from_numpy(np.stack(kers_c)[:, None]).float()
    Ws = torch.from_numpy(np.stack(kers_s)[:, None]).float()
    x = torch.from_numpy(img32[:, None]).float()
    parts = []
    for i0 in range(0, G, 512):
        xb = x[i0 : i0 + 512]
        gc = F.conv2d(xb, Wc, padding=max_k // 2)
        gs = F.conv2d(xb, Ws, padding=max_k // 2)
        pooled = torch.cat(
            [
                F.adaptive_avg_pool2d(torch.relu(gc), 8).flatten(1),
                F.adaptive_avg_pool2d(torch.relu(-gc), 8).flatten(1),
                F.adaptive_avg_pool2d(torch.sqrt(gc * gc + gs * gs + 1e-6), 8).flatten(1),
            ],
            1,
        )
        parts.append(pooled.numpy())
    gabor_vec = np.concatenate(parts, 0)

    dist_feats = np.empty((G, 16 * 16 + 8 * 8), np.float32)
    for i in range(G):
        fg = img[i] >= 0.5
        if fg.any() and (~fg).any():
            signed = (distance_transform_edt(fg) - distance_transform_edt(~fg)).astype(np.float32)
        else:
            signed = np.zeros_like(img[i], np.float32)
        signed = np.clip(signed / 8.0, -1, 1)
        s16 = signed.reshape(16, 4, 16, 4).mean((1, 3))
        s8 = s16.reshape(8, 2, 8, 2).mean((1, 3))
        dist_feats[i] = np.concatenate([s16.ravel(), s8.ravel()])

    ocf_list = []
    for i in range(G):
        feats_i = []
        for sigma in (1.0, 2.0, 4.0):
            sm = gaussian_filter(img[i], sigma=sigma, mode="nearest")
            gy, gx = np.gradient(sm)
            gyy, _ = np.gradient(gy)
            gxy, gxx = np.gradient(gx)
            for a in np.arange(4) * (np.pi / 4):
                c, s = np.cos(a), np.sin(a)
                v = c * c * gxx + 2 * s * c * gxy + s * s * gyy
                e = (v * v).astype(np.float32)
                e16 = e.reshape(16, 4, 16, 4).mean((1, 3))
                e8 = e16.reshape(8, 2, 8, 2).mean((1, 3))
                feats_i.append(e16.ravel())
                feats_i.append(e8.ravel())
        ocf_list.append(np.concatenate(feats_i))
    ocf_vec = np.stack(ocf_list, 0).astype(np.float32)
    ink = np.concatenate([img16.reshape(G, -1), img8.reshape(G, -1)], 1)
    return np.concatenate([gabor_vec, dist_feats, ocf_vec, ink], 1).astype(np.float32)


def _imagenet_batch(crisp64: np.ndarray, size: int = 128):
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(crisp64).float().unsqueeze(1)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    x = x.repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


def features_k2_resnet18(crisp64: np.ndarray, device: str = "cpu") -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from torchvision.models import resnet18, ResNet18_Weights

    net = resnet18(weights=ResNet18_Weights.DEFAULT).to(device).eval()
    feats = {}

    def hook(name):
        def _h(_m, _i, o):
            feats[name] = o

        return _h

    net.layer1.register_forward_hook(hook("l1"))
    net.layer2.register_forward_hook(hook("l2"))
    net.layer3.register_forward_hook(hook("l3"))
    outs = []
    with torch.no_grad():
        X = _imagenet_batch(crisp64)
        for i0 in range(0, len(X), 64):
            xb = X[i0 : i0 + 64].to(device)
            _ = net(xb)
            outs.append(
                torch.cat(
                    [
                        F.adaptive_avg_pool2d(feats["l1"], 8).flatten(1),
                        F.adaptive_avg_pool2d(feats["l2"], 8).flatten(1),
                        F.adaptive_avg_pool2d(feats["l3"], 4).flatten(1),
                    ],
                    1,
                )
                .cpu()
                .numpy()
            )
    return np.concatenate(outs, 0).astype(np.float32)


def features_k3_convnext(crisp64: np.ndarray, device: str = "cpu") -> tuple[np.ndarray | None, str]:
    try:
        import torch
        import torch.nn.functional as F
        from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
    except Exception as ex:
        return None, f"CONVNEXT_OFFLINE_SKIP:import ({type(ex).__name__})"
    try:
        net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).to(device).eval()
    except Exception as ex:
        return None, f"CONVNEXT_OFFLINE_SKIP:weights ({type(ex).__name__})"

    feats = {}

    def hook(name):
        def _h(_m, _i, o):
            feats[name] = o

        return _h

    children = list(net.features.children())
    for idx, name in ((1, "s1"), (3, "s2"), (5, "s3")):
        if idx >= len(children):
            return None, f"CONVNEXT_OFFLINE_SKIP:missing_stage_{idx}"
        children[idx].register_forward_hook(hook(name))
    outs = []
    with torch.no_grad():
        X = _imagenet_batch(crisp64)
        for i0 in range(0, len(X), 32):
            xb = X[i0 : i0 + 32].to(device)
            _ = net.features(xb)
            parts = []
            for name, pool in (("s1", 8), ("s2", 8), ("s3", 4)):
                if name not in feats:
                    return None, f"CONVNEXT_OFFLINE_SKIP:missing_hook_{name}"
                parts.append(F.adaptive_avg_pool2d(feats[name], pool).flatten(1))
            outs.append(torch.cat(parts, 1).cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32), "LOADED"


def standardize_tr(F: np.ndarray, tr: np.ndarray) -> np.ndarray:
    mu = F[tr].mean(0, keepdims=True)
    sd = np.maximum(F[tr].std(0, keepdims=True), 1e-4)
    return ((F - mu) / sd).astype(np.float32)
