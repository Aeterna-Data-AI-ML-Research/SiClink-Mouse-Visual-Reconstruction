#!/usr/bin/env python3
"""Val-S1 synergy: pure DDPM medoid vs FWD-reranked vs hybrid pool (8 DDPM ∪ Top-16).

Requires runs/solo_s1_ddpm/ep120_samples_k8.npz + Forward-V1 ckpt.
Official src.ocf.score called ≤340× per method. ALLOW_KAGGLE_SUBMIT=False.
"""
from __future__ import annotations

import json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))
from siclink.features import apply_vst, count_matrix
from siclink.losses import OrientedContourBank
from siclink.ocf_approx import mbr_select
from siclink.ocf_bank import row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import rank_gauss_block

assert ALLOW_KAGGLE_SUBMIT is False
CROP = (slice(11, 54), slice(15, 53))
OUT = ROOT / "runs/solo_s1_ddpm"
FWD = ROOT / "runs/solo_forward_v1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
S_PATH = ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz"


class ResBlock(torch.nn.Module):
    def __init__(self, c, c_out=None, stride=1):
        super().__init__()
        c_out = c_out or c
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(c, c_out, 3, stride=stride, padding=1, bias=False),
            torch.nn.GroupNorm(8, c_out), torch.nn.GELU(),
            torch.nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), torch.nn.GroupNorm(8, c_out),
        )
        self.skip = torch.nn.Conv2d(c, c_out, 1, stride=stride) if stride != 1 or c != c_out else torch.nn.Identity()

    def forward(self, x):
        return F.gelu(self.conv(x) + self.skip(x))


class ForwardV1Real(torch.nn.Module):
    def __init__(self, n_units=134, n_sess=3, t_bins=40, width=64):
        super().__init__()
        self.stem = torch.nn.Sequential(torch.nn.Conv2d(13, width, 3, padding=1), torch.nn.GELU())
        self.s1 = ResBlock(width, width)
        self.d1 = ResBlock(width, width * 2, stride=2)
        self.s2 = ResBlock(width * 2, width * 2)
        self.d2 = ResBlock(width * 2, width * 2, stride=2)
        self.s3 = ResBlock(width * 2, 128)
        self.xy = torch.nn.Parameter(torch.zeros(n_units, 2))
        self.log_sig = torch.nn.Parameter(torch.zeros(n_units) - 0.5)
        self.temp = torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, t_bins))
        self.sess_g = torch.nn.Embedding(n_sess, n_units)
        self.sess_b = torch.nn.Embedding(n_sess, n_units)

    def encode_base(self, x13):
        h = self.s3(self.d2(self.s2(self.d1(self.s1(self.stem(x13))))))
        b, _, hh, ww = h.shape
        yy = torch.linspace(-1, 1, hh, device=h.device).view(1, 1, hh, 1).expand(b, 1, hh, ww)
        xx = torch.linspace(-1, 1, ww, device=h.device).view(1, 1, 1, ww).expand(b, 1, hh, ww)
        grid = torch.cat([yy, xx], 1)
        mu, sig = torch.tanh(self.xy), F.softplus(self.log_sig).view(1, -1, 1, 1) + 0.05
        d2 = (grid[:, None, 0] - mu[None, :, 0, None, None]) ** 2 + (grid[:, None, 1] - mu[None, :, 1, None, None]) ** 2
        w = torch.exp(-0.5 * d2 / (sig ** 2))
        w = w / w.sum((-2, -1), keepdim=True).clamp_min(1e-6)
        feat = (h[:, None] * w[:, :, None]).sum((-2, -1))
        return self.temp(feat)

    def apply_session(self, h_base, sess):
        return h_base * self.sess_g(sess)[:, :, None] + self.sess_b(sess)[:, :, None]


def build_glyph13(bin_u8, device):
    bank = OrientedContourBank().to(device)
    with torch.no_grad():
        mag = bank.magnitudes(torch.from_numpy((bin_u8 >= 128).astype(np.float32)[:, None]).to(device)).cpu().numpy()
    g13 = np.concatenate([(bin_u8 >= 128).astype(np.float32)[:, None], mag], 1)
    mask = np.zeros_like(g13); mask[:, :, CROP[0], CROP[1]] = 1.0
    return (g13 * mask).astype(np.float32)


def crisp(x01, thr=0.5):
    from scipy import ndimage
    y = ((x01 >= thr).astype(np.uint8) * 255)
    canvas = np.zeros((64, 64), np.uint8); canvas[CROP] = y[CROP]
    lab, n = ndimage.label(canvas >= 128)
    out = canvas.copy()
    for i in range(1, n + 1):
        if (lab == i).sum() < 4:
            out[lab == i] = 0
    return out


def contour_sims(cands_u8):
    bank = OrientedContourBank()
    with torch.no_grad():
        m = bank.magnitudes(torch.from_numpy((cands_u8 >= 128).astype(np.float32)[:, None]))
        m = m[:, :, CROP[0], CROP[1]].reshape(len(cands_u8), -1)
        m = m / m.norm(dim=1, keepdim=True).clamp_min(1e-6)
        return (m @ m.T).cpu().numpy()


def main():
    t0 = time.perf_counter()
    samp_path = OUT / "ep120_samples_k8.npz"
    assert samp_path.exists(), f"missing {samp_path} — finish DDPM ep120 first"
    z = np.load(samp_path)
    samples = z["samples"]  # K,340,H,W float01
    yt = z["yt"].astype(np.int64)
    thr = float(z["thr"]) if "thr" in z.files else 0.5
    K, N = samples.shape[0], samples.shape[1]
    assert N == 340 and K == 8

    data = resolve_official_root(cache_tmp=True)
    fold = build_fold_protocol(data, fold=0, seed=0)
    bin_pics = binarize_glyphs(fold["pictures"])
    seen = np.array(sorted({int(it["target"]) for it in fold["val_s2"] if it["mouse"] == "mice1"}), np.int64)
    S = np.load(S_PATH)["S"].astype(np.float32); np.fill_diagonal(S, 100.0)
    c2i = {int(g): i for i, g in enumerate(seen)}

    # spikes for Val-S1
    from scripts.solo_real_s1_ddpm import extract_ut  # reuse
    # inline extract to avoid import side effects
    def extract_ut_local(block, bin_ms=5, t0=5, t1=45):
        flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
        n_bins = flat.shape[1] // block.n_units
        cube = flat.reshape(len(block), block.n_units, n_bins)[:, :, t0:t1]
        return apply_vst(cube.reshape(len(block), -1), "anscombe").astype(np.float32)

    U = None
    sess_rg = {}
    for block in fold["blocks"].values():
        if block.mouse != "mice1" or block.targets is None:
            continue
        rg = rank_gauss_block(extract_ut_local(block).reshape(len(block), -1))
        U = block.n_units
        sess_rg[block.session] = rg.reshape(len(block), U, 40)

    s1 = [it for it in fold["val_s1"] if it["mouse"] == "mice1"]
    Q = []
    for it in s1:
        vecs = []
        for m in it["members"]:
            sess = m.block_key.split("/", 1)[1]
            vecs.append(sess_rg[sess][m.sample_index])
        V = np.stack(vecs)
        pick = np.random.default_rng(int(it["target"])).choice(len(V), size=min(16, len(V)), replace=False)
        Q.append(V[pick].mean(0))
    Q = np.stack(Q).astype(np.float32)  # 340,U,40

    # Forward-V1
    ck = torch.load(FWD / "mice1_fold0.pt", map_location="cpu")
    model = ForwardV1Real(n_units=U).to(DEVICE)
    model.load_state_dict(ck["model"]); model.eval()

    def g13_batch(imgs_u8):
        return torch.from_numpy(build_glyph13(imgs_u8, DEVICE)).to(DEVICE)

    def fwd_nll_weight(cand_u8, q_spike):
        """Higher = better match of predicted rates to observed spikes (cosine)."""
        x = g13_batch(cand_u8)
        with torch.no_grad():
            h = model.encode_base(x)
            preds = [model.apply_session(h, torch.full((len(cand_u8),), si, device=DEVICE, dtype=torch.long)) for si in range(3)]
            yhat = torch.stack(preds, 0).mean(0).cpu().numpy()  # K,U,40
        q = q_spike.reshape(1, -1)
        y = yhat.reshape(len(cand_u8), -1)
        qn = q / (np.linalg.norm(q) + 1e-8)
        yn = y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-8)
        return (yn @ qn.T)[:, 0]

    # Method 1: pure Contour-IoU medoid
    pure = []
    for i in range(N):
        cands = np.stack([crisp(samples[k, i], thr) for k in range(K)])
        sim = contour_sims(cands)
        pure.append(cands[int(sim.mean(1).argmax())])
    pure = np.stack(pure)

    # Method 2: FWD-weighted Contour medoid
    fwd_med = []
    for i in range(N):
        cands = np.stack([crisp(samples[k, i], thr) for k in range(K)])
        sim = contour_sims(cands).mean(1)
        w = fwd_nll_weight(cands, Q[i])
        score = 0.5 * (sim / (sim.std() + 1e-6)) + 0.5 * (w / (w.std() + 1e-6))
        fwd_med.append(cands[int(score.argmax())])
    fwd_med = np.stack(fwd_med)

    # Method 3: hybrid pool 8 DDPM ∪ Top-16 seen (from exp03 logits)
    zc = np.load(ROOT / ".cache_tmp/exp03_oof_cache/fold0__mice1__S1.npz")
    Z = row_zscore(zc["Z_exp03"].astype(np.float32))
    classes = zc["classes"].astype(np.int64)
    hybrid = []
    for i in range(N):
        top16 = classes[np.argpartition(-Z[i], 16)[:16]]
        ddpm_c = [crisp(samples[k, i], thr) for k in range(K)]
        bank_c = [bin_pics[g] for g in top16]
        cands = np.stack(ddpm_c + bank_c)  # 24
        # FWD + Contour + exp03 score for bank glyphs
        sim = contour_sims(cands).mean(1)
        w = fwd_nll_weight(cands, Q[i])
        # bank prior from Z
        prior = np.zeros(24, np.float32)
        prior[8:] = Z[i, np.array([c2i[int(g)] for g in top16])]
        prior = (prior - prior.mean()) / (prior.std() + 1e-6)
        score = 0.4 * (sim / (sim.std() + 1e-6)) + 0.4 * (w / (w.std() + 1e-6)) + 0.2 * prior
        # also MBR-ish: prefer high S vs self for bank — skip, take argmax
        hybrid.append(cands[int(score.argmax())])
    hybrid = np.stack(hybrid)

    from src.ocf.score import score as ocf_score

    def mean_ocf(pred_u8):
        sc = [float(ocf_score((pred_u8[i] / 255.0)[None], (bin_pics[yt[i]] >= 128)[None], device="cpu")[0]) for i in range(N)]
        return float(np.mean(sc)), np.asarray(sc, np.float32)

    results = {}
    for name, pred in (("pure_ddpm_medoid", pure), ("ddpm_fwd_rerank", fwd_med), ("hybrid_8plus16", hybrid)):
        m, sc = mean_ocf(pred)
        results[name] = {"tag": "inductive", "n": 340, "mean_ocf": m}
        np.savez_compressed(OUT / f"synergy_{name}.npz", pred=pred, scores=sc, yt=yt)
        print(f"{name} OCF={m:.3f}", flush=True)

    # grid: GT / pure / hybrid
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 16, figsize=(16, 4.5))
    for j in range(16):
        ax[0, j].imshow(bin_pics[yt[j]], cmap="gray", vmin=0, vmax=255); ax[0, j].axis("off")
        ax[1, j].imshow(pure[j], cmap="gray", vmin=0, vmax=255); ax[1, j].axis("off")
        ax[2, j].imshow(hybrid[j], cmap="gray", vmin=0, vmax=255); ax[2, j].axis("off")
    ax[0, 0].set_ylabel("GT"); ax[1, 0].set_ylabel("DDPM"); ax[2, 0].set_ylabel("Hybrid")
    fig.tight_layout(); fig.savefig(OUT / "solo_s1_ddpm_ep120_grid.png", dpi=120); plt.close()

    # scoreboard stub from existing JSON if present
    board = {
        "allow_kaggle_submit": False,
        "val_s1_synergy": results,
        "elapsed_sec": time.perf_counter() - t0,
    }
    audit = FWD / "audit_fuse_fold0_mice1.json"
    if audit.exists():
        a = json.loads(audit.read_text())
        board["forward_v1"] = a.get("forward_v1_inductive")
        board["fusion_inductive_equal_mean_w035"] = a.get("fusion_inductive_equal_mean_w035")
    (OUT / "synergy_val_s1.json").write_text(json.dumps(board, indent=2), encoding="utf-8")
    print(json.dumps(board, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
