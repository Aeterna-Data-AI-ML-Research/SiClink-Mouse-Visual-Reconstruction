"""Fast approximate pairwise OCF (oriented Soft-IoU) + MBR reranking."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .losses import OrientedContourBank
from .paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


@torch.no_grad()
def contour_energy_maps(
    glyphs01: torch.Tensor,
    *,
    bank: OrientedContourBank | None = None,
    pool: int = 4,
) -> torch.Tensor:
    """glyphs01 (G,1,H,W) in {0,1} → (G, D) nonneg contour energy (pooled)."""
    if bank is None:
        bank = OrientedContourBank().to(glyphs01.device)
    mag = bank.magnitudes(glyphs01)  # (G,12,H,W)
    mag = F.max_pool2d(mag, kernel_size=3, stride=1, padding=1)
    if pool > 1:
        mag = F.avg_pool2d(mag, kernel_size=pool, stride=pool)
    return mag.flatten(1).clamp_min(0.0)


@torch.no_grad()
def pairwise_soft_iou_matrix(
    energy: torch.Tensor,
    *,
    chunk: int = 128,
) -> torch.Tensor:
    """
    energy: (G, D) ≥ 0
    returns S (G, G) in [0, 100]: 100 * sum(min)/sum(max)
    Chunked to fit MPS memory.
    """
    g, d = energy.shape
    device = energy.device
    # precompute row sums
    row_sum = energy.sum(1)  # (G,)
    S = torch.empty(g, g, device=device, dtype=torch.float32)
    for i0 in range(0, g, chunk):
        i1 = min(g, i0 + chunk)
        a = energy[i0:i1]  # (C, D)
        # |a-b|_1 via (a+b) - 2*min → use broadcast chunks against all
        # sum(min) = 0.5 * (sum_a + sum_b - L1)
        # compute L1 in sub-chunks over columns of b
        block = torch.empty(i1 - i0, g, device=device, dtype=torch.float32)
        for j0 in range(0, g, chunk):
            j1 = min(g, j0 + chunk)
            b = energy[j0:j1]  # (C2, D)
            # L1: (C, C2)
            l1 = (a.unsqueeze(1) - b.unsqueeze(0)).abs().sum(-1)
            sa = row_sum[i0:i1].unsqueeze(1)
            sb = row_sum[j0:j1].unsqueeze(0)
            inter = 0.5 * (sa + sb - l1)
            union = 0.5 * (sa + sb + l1).clamp_min(1e-6)
            block[:, j0:j1] = 100.0 * (inter / union)
        S[i0:i1] = block
    # symmetrize numerically
    S = 0.5 * (S + S.T)
    S.fill_diagonal_(100.0)
    return S


@torch.no_grad()
def pairwise_hybrid_score_matrix(energy: torch.Tensor, *, chunk: int = 128) -> torch.Tensor:
    """Blend Soft-IoU with cosine of L2-normalized contour energy (better OCF corr)."""
    g = energy.shape[0]
    device = energy.device
    # cosine component
    e_n = F.normalize(energy, dim=1)
    cos = e_n @ e_n.t()  # [-1,1]
    cos01 = (cos + 1.0) * 50.0  # [0,100]
    # Soft-IoU component
    iou = pairwise_soft_iou_matrix(energy, chunk=chunk)
    # geometric mean favors agreement
    S = torch.sqrt(iou.clamp_min(0) * cos01.clamp_min(0))
    S.fill_diagonal_(100.0)
    return S


@torch.no_grad()
def build_shift_aligned_pair_matrix(
    bin_pics_u8: np.ndarray,
    *,
    device: torch.device,
    pool: int = 4,
    shift_max: int = 2,
    chunk: int = 48,
) -> np.ndarray:
    """Max Soft-IoU×cosine over integer shifts (dx,dy)∈[-shift_max..shift_max]^2."""
    t0 = time.perf_counter()
    g01 = torch.from_numpy((bin_pics_u8.astype(np.float32) / 255.0)[:, None, :, :]).to(device)
    bank = OrientedContourBank().to(device)
    g = g01.shape[0]
    # base energy for all glyphs
    e0 = contour_energy_maps(g01, bank=bank, pool=pool)
    e0n = F.normalize(e0, dim=1)
    # start with unshifted hybrid
    S = pairwise_hybrid_score_matrix(e0, chunk=chunk)
    shifts = [(dx, dy) for dx in range(-shift_max, shift_max + 1) for dy in range(-shift_max, shift_max + 1)]
    shifts = [(dx, dy) for dx, dy in shifts if not (dx == 0 and dy == 0)]
    for dx, dy in shifts:
        # shift query glyphs; compare to unshifted gallery energies via cosine (fast) + soft update
        shifted = torch.roll(g01, shifts=(dx, dy), dims=(-2, -1))
        es = contour_energy_maps(shifted, bank=bank, pool=pool)
        esn = F.normalize(es, dim=1)
        cos = (esn @ e0n.t()).clamp(-1, 1)
        cos01 = (cos + 1.0) * 50.0
        # approximate Soft-IoU via hybrid geometric mean with cos only for speed under time-box
        # (full Soft-IoU per shift would be O(25) slower)
        S = torch.maximum(S, cos01)
    S.fill_diagonal_(100.0)
    S_np = S.cpu().numpy().astype(np.float32)
    print(
        f"S_pair_aligned {S_np.shape} built in {time.perf_counter()-t0:.2f}s "
        f"on {device} pool={pool} shifts={len(shifts)+1}",
        flush=True,
    )
    return S_np


def build_glyph_pair_matrix(
    bin_pics_u8: np.ndarray,
    *,
    device: torch.device | None = None,
    cache_path: Path | None = None,
    pool: int = 2,
    force: bool = False,
    aligned: bool = False,
    shift_max: int = 2,
) -> np.ndarray:
    """Build / load (G,G) float32 approx OCF matrix for binarized glyphs."""
    if cache_path is not None and cache_path.exists() and not force:
        return np.load(cache_path)["S_pair"].astype(np.float32)
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.perf_counter()
    if aligned:
        S_np = build_shift_aligned_pair_matrix(
            bin_pics_u8, device=device, pool=max(pool, 4), shift_max=shift_max
        )
    else:
        g01 = (bin_pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
        x = torch.from_numpy(g01).to(device)
        bank = OrientedContourBank().to(device)
        energy = contour_energy_maps(x, bank=bank, pool=pool)
        S = pairwise_hybrid_score_matrix(energy, chunk=64 if device.type == "mps" else 256)
        S_np = S.cpu().numpy().astype(np.float32)
        print(f"S_pair {S_np.shape} built in {time.perf_counter()-t0:.2f}s on {device} pool={pool}", flush=True)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, S_pair=S_np, pool=np.array([pool]), aligned=np.array([int(aligned)]))
    return S_np


def correlate_approx_vs_official(
    bin_pics_u8: np.ndarray,
    S_pair: np.ndarray,
    *,
    n_pairs: int = 256,
    seed: int = 0,
) -> float:
    """Pearson r between S_pair and official eval_ocf_uint8 on random pairs."""
    from .metrics import eval_ocf_uint8

    rng = np.random.default_rng(seed)
    g = len(bin_pics_u8)
    i = rng.integers(0, g, size=n_pairs)
    j = rng.integers(0, g, size=n_pairs)
    approx = S_pair[i, j]
    official = eval_ocf_uint8(bin_pics_u8[i], bin_pics_u8[j], device="cpu", batch_size=64)
    if approx.std() < 1e-8 or official.std() < 1e-8:
        return float("nan")
    r = float(np.corrcoef(approx, official)[0, 1])
    return r


def zscore_logits(logits: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-row z-score over class dimension."""
    mu = logits.mean(axis=-1, keepdims=True)
    sd = logits.std(axis=-1, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    return ((logits - mu) / sd).astype(np.float32)


def softmax_np(logits: np.ndarray, tau: float = 1.0) -> np.ndarray:
    x = logits / max(tau, 1e-6)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def mbr_select(
    logits: np.ndarray,
    S_pair: np.ndarray,
    *,
    gallery_ids: np.ndarray | None = None,
    tau: float = 1.0,
    top_m: int | None = 24,
) -> np.ndarray:
    """
    logits: (N, G_logits) aligned with columns of S_pair if gallery_ids is None,
            else columns index into gallery_ids subset of S_pair rows/cols.
    Returns predicted glyph ids (N,).
    """
    if gallery_ids is None:
        # logits cover full S_pair
        p = softmax_np(logits, tau=tau)
        if top_m is not None and top_m < logits.shape[1]:
            # restrict posterior mass to Top-M then renormalize
            idx = np.argpartition(-logits, top_m, axis=1)[:, :top_m]
            mask = np.zeros_like(p)
            rows = np.arange(len(p))[:, None]
            mask[rows, idx] = p[rows, idx]
            mask = mask / mask.sum(axis=1, keepdims=True).clip(min=1e-8)
            p = mask
        expected = p @ S_pair  # (N, G)
        return expected.argmax(1).astype(np.int64)

    # logits over subset gallery_ids
    gallery_ids = np.asarray(gallery_ids, dtype=np.int64)
    p = softmax_np(logits, tau=tau)
    if top_m is not None and top_m < logits.shape[1]:
        idx = np.argpartition(-logits, top_m, axis=1)[:, :top_m]
        mask = np.zeros_like(p)
        rows = np.arange(len(p))[:, None]
        mask[rows, idx] = p[rows, idx]
        mask = mask / mask.sum(axis=1, keepdims=True).clip(min=1e-8)
        p = mask
    S_sub = S_pair[np.ix_(gallery_ids, gallery_ids)]  # (Gs, Gs)
    expected = p @ S_sub  # (N, Gs)
    return gallery_ids[expected.argmax(1)].astype(np.int64)


def mbr_open_set_bank(
    query_energy: np.ndarray,
    bank_energy: np.ndarray,
    bank_ids: np.ndarray,
    S_pair: np.ndarray,
    *,
    posterior: np.ndarray | None = None,
    tau: float = 1.0,
) -> np.ndarray:
    """
    Open-set S1: pick seen bank glyph maximizing expected Soft-IoU with posterior
    over bank (or nearest contour match if posterior is None).

    query_energy unused if posterior provided; kept for API symmetry.
    posterior: (N, Gs) over bank_ids; if None, use cosine of energies as logits.
    """
    if posterior is None:
        # cosine logits vs bank
        q = query_energy / (np.linalg.norm(query_energy, axis=1, keepdims=True) + 1e-8)
        b = bank_energy / (np.linalg.norm(bank_energy, axis=1, keepdims=True) + 1e-8)
        logits = q @ b.T
        return mbr_select(logits, S_pair, gallery_ids=bank_ids, tau=tau, top_m=24)
    return mbr_select(posterior, S_pair, gallery_ids=bank_ids, tau=tau, top_m=24)
