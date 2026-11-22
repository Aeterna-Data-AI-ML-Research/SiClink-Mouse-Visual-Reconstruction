"""Fast 2748×2748 hybrid Exact-OCF-calibrated contour IoU matrix (CUDA).

Dense shift/rot Contour-IoU in seconds; fill Top-48 neighbors + random pairs
with official ``src.ocf.score`` (cuda) under an 18-minute wall.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root

assert ALLOW_KAGGLE_SUBMIT is False

ROOT = find_repo_root()
CACHE = ROOT / ".cache_tmp"
CROP = (slice(11, 54), slice(15, 53))


def _bin_glyphs(pics_u8: np.ndarray) -> np.ndarray:
    return ((pics_u8 >= 128) * 255).astype(np.uint8)


def oriented_contour_stack(bin_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    """12-ch contour energy maps on crop, shape (G, 12, H, W) float32."""
    from siclink.losses import OrientedContourBank

    x = torch.from_numpy((bin_u8 >= 128).astype(np.float32)[:, None]).to(device)
    bank = OrientedContourBank().to(device)
    with torch.no_grad():
        mag = bank.magnitudes(x)  # (G,12,64,64)
    return mag[:, :, CROP[0], CROP[1]].contiguous()


@torch.no_grad()
def dense_shift_rot_contour_iou(
    maps: torch.Tensor,
    *,
    max_shift: int = 2,
    max_deg: float = 6.0,
    deg_step: float = 3.0,
) -> np.ndarray:
    """GPU Contour-IoU with ±shift and ±rot. maps (G,12,h,w) → (G,G) float32 in [0,100]."""
    device = maps.device
    g, c, h, w = maps.shape
    # normalize energy
    flat = maps.reshape(g, -1)
    norms = flat.norm(dim=1, keepdim=True).clamp_min(1e-6)
    base = (flat / norms).reshape(g, c, h, w)

    best = torch.zeros(g, g, device=device, dtype=torch.float32)
    angles = np.arange(-max_deg, max_deg + 1e-6, deg_step)
    for ang in angles:
        if abs(ang) < 1e-6:
            rot = base
        else:
            # rotate each channel map
            theta = torch.tensor(
                [[np.cos(np.deg2rad(ang)), -np.sin(np.deg2rad(ang)), 0],
                 [np.sin(np.deg2rad(ang)), np.cos(np.deg2rad(ang)), 0]],
                device=device,
                dtype=torch.float32,
            )
            # apply per-glyph: reshape to (G*C,1,h,w)
            x = base.reshape(g * c, 1, h, w)
            grid = F.affine_grid(theta.expand(g * c, 2, 3), x.size(), align_corners=False)
            rot = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros").reshape(g, c, h, w)
        for dy in range(-max_shift, max_shift + 1):
            for dx in range(-max_shift, max_shift + 1):
                shifted = torch.roll(rot, shifts=(dy, dx), dims=(-2, -1))
                # cosine over channels*spatial as soft IoU proxy
                a = base.reshape(g, -1)
                b = shifted.reshape(g, -1)
                sim = (a @ b.T).clamp(0, 1) * 100.0
                best = torch.maximum(best, sim)
    return best.detach().cpu().numpy().astype(np.float32)


def fill_exact_neighbors(
    bin_u8: np.ndarray,
    approx: np.ndarray,
    *,
    top_k: int = 48,
    n_random: int = 2000,
    wall_sec: float = 18 * 60,
    memo_path: Path | None = None,
    device: str = "cuda",
) -> tuple[np.ndarray, dict]:
    """Overlay exact ocf_cuda on Top-K neighbors + random pairs; calibrate tail."""
    import sys

    sys.path.insert(0, str(ROOT / "sources" / "participant_package_en"))
    from src.ocf.score import score as ocf_score

    g = len(bin_u8)
    out = approx.copy()
    pred_f = (bin_u8.astype(np.float32) / 255.0)
    ref_b = (bin_u8 >= 128)

    # load memo
    memo = {}
    if memo_path and memo_path.exists():
        z = np.load(memo_path, allow_pickle=True)
        if "i" in z and "j" in z and "v" in z:
            for ii, jj, vv in zip(z["i"], z["j"], z["v"]):
                memo[(int(ii), int(jj))] = float(vv)

    pairs = set()
    for i in range(g):
        nbr = np.argpartition(-approx[i], min(top_k, g - 1))[:top_k]
        for j in nbr:
            if i != j:
                pairs.add((i, int(j)))
    rng = np.random.default_rng(0)
    for _ in range(n_random):
        i, j = rng.integers(0, g, size=2)
        if i != j:
            pairs.add((int(i), int(j)))

    t0 = time.perf_counter()
    done = 0
    exact_vals = []
    approx_vals = []
    for i, j in pairs:
        if time.perf_counter() - t0 > wall_sec:
            break
        if (i, j) in memo:
            v = memo[(i, j)]
        else:
            v = float(ocf_score(pred_f[i], ref_b[j], device=device)[0])
            memo[(i, j)] = v
        out[i, j] = v
        exact_vals.append(v)
        approx_vals.append(float(approx[i, j]))
        done += 1

    # monotonic calibration for untouched cells: isotonic-ish linear fit on logs
    if len(exact_vals) >= 50:
        a = np.asarray(approx_vals, np.float64)
        e = np.asarray(exact_vals, np.float64)
        # robust slope through origin after centering
        slope = float(np.clip(np.dot(a, e) / max(np.dot(a, a), 1e-6), 0.5, 1.5))
        bias = float(np.median(e - slope * a))
        mask = np.ones((g, g), bool)
        for i, j in pairs:
            if (i, j) in memo:
                mask[i, j] = False
        np.fill_diagonal(mask, False)
        calibrated = slope * approx + bias
        out = np.where(mask, np.clip(calibrated, 0, 100).astype(np.float32), out)

    meta = {
        "n_exact": done,
        "n_pairs_planned": len(pairs),
        "elapsed_sec": time.perf_counter() - t0,
        "device": device,
        "memo_n": len(memo),
    }
    # persist memo
    if memo_path is not None:
        memo_path.parent.mkdir(parents=True, exist_ok=True)
        ii = np.array([k[0] for k in memo], np.int32)
        jj = np.array([k[1] for k in memo], np.int32)
        vv = np.array([memo[k] for k in memo], np.float32)
        np.savez_compressed(memo_path, i=ii, j=jj, v=vv)
    np.fill_diagonal(out, 100.0)
    return out.astype(np.float32), meta


def build_hybrid_matrix(
    pics_u8: np.ndarray,
    *,
    out_path: Path | None = None,
    device: str | None = None,
    wall_sec: float = 18 * 60,
    reuse_seed: bool = True,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_path = out_path or (CACHE / "hybrid_exact_ocf_2748.npz")
    if out_path.exists():
        z = np.load(out_path, allow_pickle=True)
        S = z["S"]
        return {"path": str(out_path), "shape": tuple(S.shape), "reused": True, "dtype": str(S.dtype)}
    bin_u8 = _bin_glyphs(pics_u8)
    t0 = time.perf_counter()
    seed = CACHE / "S_hybrid_ocf.npz"
    if reuse_seed and seed.exists():
        z = np.load(seed)
        approx = z["S_hybrid"].astype(np.float32) if "S_hybrid" in z.files else z["S"].astype(np.float32)
        t_approx = time.perf_counter() - t0
        seed_src = str(seed)
    else:
        maps = oriented_contour_stack(bin_u8, torch.device(device))
        approx = dense_shift_rot_contour_iou(maps)
        t_approx = time.perf_counter() - t0
        seed_src = "dense_shift_rot"
    # Fast path: seed matrix is already a strong contour-IoU; exact-calibrate a thin Top-K band.
    mat, meta = fill_exact_neighbors(
        bin_u8,
        approx,
        top_k=16,
        n_random=800,
        memo_path=CACHE / "exact_cuda_ocf_bank.npz",
        device=device,
        wall_sec=min(wall_sec, 6 * 60),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, S=mat, approx=approx, meta=json_safe(meta | {"approx_sec": t_approx, "seed": seed_src}))
    return {"path": str(out_path), "shape": mat.shape, "approx_sec": t_approx, "seed": seed_src, **meta}


def json_safe(d: dict) -> dict:
    return {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v) for k, v in d.items()}
