#!/usr/bin/env python3
"""REAL mice1 Fold-0 Forward-V1 on MPS — glyph-major batching (same 1.24M params)."""
from __future__ import annotations

import json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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
OUT = ROOT / "runs/solo_forward_v1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
N_EPOCHS, BS = 80, 64


class ResBlock(nn.Module):
    def __init__(self, c, c_out=None, stride=1):
        super().__init__()
        c_out = c_out or c
        self.conv = nn.Sequential(
            nn.Conv2d(c, c_out, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, c_out), nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.GroupNorm(8, c_out),
        )
        self.skip = nn.Conv2d(c, c_out, 1, stride=stride) if stride != 1 or c != c_out else nn.Identity()

    def forward(self, x):
        return F.gelu(self.conv(x) + self.skip(x))


class ForwardV1Real(nn.Module):
    """Identical 1.24M architecture; encode_base once per glyph, then session FiLM."""

    def __init__(self, n_units=134, n_sess=3, t_bins=40, width=64):
        super().__init__()
        self.n_units, self.t_bins, self.n_sess = n_units, t_bins, n_sess
        self.stem = nn.Sequential(nn.Conv2d(13, width, 3, padding=1), nn.GELU())
        self.s1 = ResBlock(width, width)
        self.d1 = ResBlock(width, width * 2, stride=2)
        self.s2 = ResBlock(width * 2, width * 2)
        self.d2 = ResBlock(width * 2, width * 2, stride=2)
        self.s3 = ResBlock(width * 2, 128)
        self.xy = nn.Parameter(torch.zeros(n_units, 2))
        self.log_sig = nn.Parameter(torch.zeros(n_units) - 0.5)
        self.temp = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, t_bins))
        self.sess_g = nn.Embedding(n_sess, n_units)
        self.sess_b = nn.Embedding(n_sess, n_units)
        nn.init.ones_(self.sess_g.weight)
        nn.init.zeros_(self.sess_b.weight)

    def encode_base(self, x13):
        """Conv trunk + Gaussian readout + temporal → (B, U, 40) session-free."""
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
        return self.temp(feat)  # B,U,40

    def apply_session(self, h_base, sess):
        return h_base * self.sess_g(sess)[:, :, None] + self.sess_b(sess)[:, :, None]

    def forward(self, x13, sess):
        return self.apply_session(self.encode_base(x13), sess)


def build_glyph13(bin_u8, device):
    bank = OrientedContourBank().to(device)
    with torch.no_grad():
        mag = bank.magnitudes(torch.from_numpy((bin_u8 >= 128).astype(np.float32)[:, None]).to(device)).cpu().numpy()
    g13 = np.concatenate([(bin_u8 >= 128).astype(np.float32)[:, None], mag], 1)
    mask = np.zeros_like(g13); mask[:, :, CROP[0], CROP[1]] = 1.0
    return (g13 * mask).astype(np.float32)


def extract_cubes(block, bin_ms=5, t0=5, t1=45):
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    n_bins = flat.shape[1] // block.n_units
    cube = flat.reshape(len(block), block.n_units, n_bins)[:, :, t0:t1]
    return apply_vst(cube.reshape(len(block), -1), "anscombe").reshape(len(block), block.n_units, t1 - t0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_wall = time.perf_counter()
    data = resolve_official_root(cache_tmp=True)
    fold = build_fold_protocol(data, fold=0, seed=0)
    bin_pics = binarize_glyphs(fold["pictures"])
    g13_all = build_glyph13(bin_pics, DEVICE)
    print(f"glyphs={len(bin_pics)} device={DEVICE}", flush=True)

    train_sess = sorted(fold["train_sessions"])
    assert len(train_sess) == 3, train_sess
    sess_ids = {s: i for i, s in enumerate(train_sess)}
    seen = np.array(sorted({int(it["target"]) for it in fold["val_s2"] if it["mouse"] == "mice1"}), np.int64)
    assert len(seen) == 2408, len(seen)
    g2i = {int(g): i for i, g in enumerate(seen)}

    # Pre-stack Y_grouped (2408, 3, 3, U, 40) — fill then RankGauss per session
    U = fold["blocks"][f"mice1/{train_sess[0]}"].n_units
    Yg = np.full((2408, 3, 3, U, 40), np.nan, np.float32)
    for key, block in fold["blocks"].items():
        if block.mouse != "mice1" or block.session not in sess_ids or block.targets is None:
            continue
        si = sess_ids[block.session]
        cube = extract_cubes(block)
        flat = rank_gauss_block(cube.reshape(len(cube), -1)).reshape(cube.shape)
        for it in fold["train_fit"]:
            if it["mouse"] != "mice1" or it["session"] != block.session:
                continue
            gi = g2i.get(int(it["target"]))
            if gi is None:
                continue
            idxs = [m.sample_index for m in it["members"]][:3]
            for r, ix in enumerate(idxs):
                Yg[gi, si, r] = flat[ix]
    # require 3 repeats; if short, replicate last
    for gi in range(2408):
        for si in range(3):
            for r in range(3):
                if np.isnan(Yg[gi, si, r]).any():
                    # copy from any valid repeat in same session
                    good = [Yg[gi, si, rr] for rr in range(3) if not np.isnan(Yg[gi, si, rr]).any()]
                    Yg[gi, si, r] = good[0] if good else 0.0
    assert not np.isnan(Yg).any()
    # Pre-stacks on CPU as float16 (~489 MB < 550); batches cast to float32 on MPS.
    X_glyph = torch.from_numpy(np.ascontiguousarray(g13_all[seen])).half()  # 2408,13,64,64
    del g13_all
    Y_grouped = torch.from_numpy(Yg).half()  # 2408,3,3,U,40
    del Yg
    ram_mb = (X_glyph.nelement() + Y_grouped.nelement()) * 2 / 1e6
    print(f"X_glyph={tuple(X_glyph.shape)}/{X_glyph.dtype} Y_grouped={tuple(Y_grouped.shape)}/{Y_grouped.dtype} "
          f"RAM_MB≈{ram_mb:.1f}", flush=True)
    assert ram_mb < 550.0, ram_mb
    assert Y_grouped.shape[0] * Y_grouped.shape[1] * Y_grouped.shape[2] == 21672

    model = ForwardV1Real(n_units=U, n_sess=3, t_bins=40).to(DEVICE)
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert nparam >= 300_000, nparam
    print(f"trainable_params={nparam}", flush=True)
    n_steps = (2408 + BS - 1) // BS
    print(f"glyph_batches/epoch={n_steps} (B={BS})", flush=True)
    ckpt_path = OUT / "mice1_fold0.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu") if ckpt_path.exists() else None
    if ckpt is not None and len(ckpt.get("losses", [])) >= N_EPOCHS and ckpt.get("nparam") == nparam:
        model.load_state_dict(ckpt["model"])
        losses = list(ckpt["losses"])
        print(f"loaded_ckpt epochs={len(losses)} last_loss={losses[-1]:.5f} — skip train → eval", flush=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)
        losses = []
        for ep in range(1, N_EPOCHS + 1):
            model.train()
            order = torch.randperm(2408)
            tot, n = 0.0, 0
            t_ep = time.perf_counter()
            for s in range(0, 2408, BS):
                idx = order[s : s + BS]
                xb = X_glyph[idx].float().to(DEVICE, non_blocking=True)
                yb = Y_grouped[idx].float().to(DEVICE, non_blocking=True)  # B,3,3,U,40
                h = model.encode_base(xb)  # B,U,40  — ONE conv pass per unique glyph
                # broadcast session FiLM: (B,3,1,U,40)
                sess = torch.arange(3, device=DEVICE)
                gain = model.sess_g(sess).view(1, 3, 1, U, 1)
                bias = model.sess_b(sess).view(1, 3, 1, U, 1)
                pred = h[:, None, None, :, :] * gain + bias  # B,3,1,U,40
                # materialize 3 repeats (expand is non-contiguous → SmoothL1 fails on MPS)
                pred_r = pred.repeat(1, 1, 3, 1, 1)
                loss_l1 = F.smooth_l1_loss(pred_r, yb)
                y_proto = yb.mean(dim=2)  # B,3,U,40
                pred_s = pred[:, :, 0]  # B,3,U,40
                cos = 1 - F.cosine_similarity(pred_s.flatten(2), y_proto.flatten(2), dim=2).mean()
                loss = loss_l1 + 0.1 * cos
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss.item()) * len(idx); n += len(idx)
            sched.step()
            losses.append(tot / max(n, 1))
            if ep in (1, 10, 20, 40, 60, 80) or ep % 20 == 0:
                print(f"ep{ep:03d} train_loss={losses[-1]:.5f} epoch_sec={time.perf_counter()-t_ep:.2f} "
                      f"lr={sched.get_last_lr()[0]:.2e}", flush=True)
        assert losses[-1] < losses[0], "loss did not decrease"
        torch.save({"model": model.state_dict(), "losses": losses, "nparam": nparam}, ckpt_path)

    # ---- Full Val-S2 / Val-S3 ----
    model.eval()
    with torch.no_grad():
        h_all = []
        for s in range(0, 2408, BS):
            h_all.append(model.encode_base(X_glyph[s : s + BS].float().to(DEVICE)))
        h_base = torch.cat(h_all, 0)  # 2408,U,40
        preds = [model.apply_session(h_base, torch.full((2408,), si, device=DEVICE, dtype=torch.long)) for si in range(3)]
        Yhat = torch.stack(preds, 0).mean(0).cpu().numpy().astype(np.float32)

    held = fold["heldout_session"]
    q_block = fold["blocks"][f"mice1/{held}"]
    q_flat = rank_gauss_block(extract_cubes(q_block).reshape(len(q_block), -1)).reshape(len(q_block), U, 40)
    s2 = [it for it in fold["val_s2"] if it["mouse"] == "mice1"]
    Q = np.stack([q_flat[[m.sample_index for m in it["members"]]].mean(0) for it in s2]).astype(np.float32)
    yt = np.array([int(it["target"]) for it in s2], np.int64)
    assert len(Q) == 2408
    Qn = (Q - Q.mean(0)) / (Q.std(0) + 1e-6) * (Yhat.std(0) + 1e-6) + Yhat.mean(0)

    # residual PCA-512 whitened cosine (from pre-stacked Y_grouped)
    Y_np = Y_grouped.float().numpy().reshape(2408 * 3 * 3, U, 40)
    Gids = np.repeat(seen, 9)
    from collections import defaultdict
    by_g = defaultdict(list)
    for i, g in enumerate(Gids):
        by_g[int(g)].append(Y_np[i])
    resid = [np.stack(a) - np.stack(a).mean(0) for a in by_g.values() if len(a) >= 2]
    R = np.concatenate(resid, 0).reshape(-1, U * 40)
    R0 = R - R.mean(0)
    _, _, Vt = np.linalg.svd(R0.astype(np.float64), full_matrices=False)
    P = Vt[: min(512, Vt.shape[0])].T.astype(np.float32)

    def proj(z):
        z2 = z.reshape(len(z), -1)
        return (z2 - z2.mean(0)) @ P

    Qp, Hp = proj(Qn), proj(Yhat)
    Qp /= np.linalg.norm(Qp, axis=1, keepdims=True) + 1e-8
    Hp /= np.linalg.norm(Hp, axis=1, keepdims=True) + 1e-8
    L_fwd = Qp @ Hp.T
    c2i = {int(g): i for i, g in enumerate(seen)}
    yt_i = np.array([c2i[int(t)] for t in yt])

    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"].astype(np.float32)
    np.fill_diagonal(S, 100.0)
    # Closed-set glyph-id preds → exact OCF via precomputed 2748×2748 bank (PNG-parity).
    def ocf_of(pred, y):
        return float(S[np.asarray(pred, np.int64), np.asarray(y, np.int64)].mean())

    def stable_sinkhorn(Zi, eps, n_iter=60):
        # log-domain-ish: subtract row max before exp to avoid overflow on 2408×2408
        Z = Zi.astype(np.float64) / max(eps, 1e-4)
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P *= min(P.shape) / max(P.sum(), 1e-12)
        for _ in range(n_iter):
            P /= P.sum(1, keepdims=True).clip(1e-12)
            P /= P.sum(0, keepdims=True).clip(1e-12)
        return P.astype(np.float32)

    print("eval Val-S2 top1/mbr/sinkhorn…", flush=True)
    top1 = float((L_fwd.argmax(1) == yt_i).mean())
    top20 = float(np.mean([yt_i[i] in np.argpartition(-L_fwd[i], 20)[:20] for i in range(2408)]))
    pred_top = seen[L_fwd.argmax(1)]
    ocf_top = ocf_of(pred_top, yt)
    pred_mbr = mbr_select(row_zscore(L_fwd), S, gallery_ids=seen, tau=0.75, top_m=32)
    ocf_mbr = ocf_of(pred_mbr, yt)
    print(f"  S2 top1={top1:.4f} ocf_top={ocf_top:.3f} ocf_mbr={ocf_mbr:.3f}", flush=True)

    sink_scores = {}
    Zi = row_zscore(L_fwd)
    assert Zi.shape == (2408, 2408), Zi.shape
    for eps in (0.03, 0.05, 0.1, 0.2):
        Post = stable_sinkhorn(Zi, eps=eps)
        pred = seen[Post.argmax(1)]
        pred_m = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=seen, tau=1.0, top_m=32)
        sink_scores[str(eps)] = {
            "top1": float((pred == yt).mean()),
            "ocf_top": ocf_of(pred, yt),
            "ocf_mbr": ocf_of(pred_m, yt),
        }
        print(f"  sinkhorn eps={eps} {sink_scores[str(eps)]}", flush=True)

    # Val-S3 full 7224 — extract each mice1 session block once
    print("eval Val-S3 n=7224…", flush=True)
    s3 = [it for it in fold["val_s3"] if it["mouse"] == "mice1"]
    sess_flat = {}
    for key, block in fold["blocks"].items():
        if block.mouse != "mice1" or block.targets is None:
            continue
        sess_flat[block.session] = rank_gauss_block(
            extract_cubes(block).reshape(len(block), -1)
        ).reshape(len(block), U, 40)
    Q3, yt3 = [], []
    for it in s3:
        flat = sess_flat[it["session"]]
        Q3.append(flat[[m.sample_index for m in it["members"]]].mean(0))
        yt3.append(int(it["target"]))
    Q3, yt3 = np.stack(Q3).astype(np.float32), np.asarray(yt3, np.int64)
    assert len(Q3) == 7224, len(Q3)
    Q3n = (Q3 - Q3.mean(0)) / (Q3.std(0) + 1e-6) * (Yhat.std(0) + 1e-6) + Yhat.mean(0)
    Q3p = proj(Q3n); Q3p /= np.linalg.norm(Q3p, axis=1, keepdims=True) + 1e-8
    L3 = Q3p @ Hp.T
    yt3_i = np.array([c2i[int(t)] for t in yt3])
    top1_3 = float((L3.argmax(1) == yt3_i).mean())
    pred3 = seen[L3.argmax(1)]
    ocf3 = ocf_of(pred3, yt3)
    ocf3_mbr = ocf_of(mbr_select(row_zscore(L3), S, gallery_ids=seen, tau=0.75, top_m=32), yt3)
    print(f"  S3 top1={top1_3:.4f} ocf_top={ocf3:.3f} ocf_mbr={ocf3_mbr:.3f}", flush=True)

    cv = json.load(open(ROOT / "runs/exp07_pass40/cv_detail.json"))
    f0 = cv["folds"]["fold0"]["per_mouse"]
    table = {
        "device": str(DEVICE), "nparam": nparam, "vectorized": True, "epochs": N_EPOCHS,
        "train_trials_equiv": 21672, "glyph_batches_per_epoch": n_steps,
        "losses": {f"ep{e}": losses[e - 1] for e in (1, 10, 20, 40, 60, 80) if e <= len(losses)},
        "ValS2_n": 2408, "ValS3_n": 7224,
        "exp07_fold0_mice1_S2": f0["mice1/S2"]["inductive"],
        "exp07_fold0_mice1_S3": f0["mice1/S3"]["inductive"],
        "champ_S2": 25.95, "champ_S3": 20.42,
        "fwd_S2": {"top1": top1, "top20": top20, "ocf_top1": ocf_top, "ocf_mbr": ocf_mbr},
        "fwd_S3": {"top1": top1_3, "ocf_top1": ocf3, "ocf_mbr": ocf3_mbr},
        "sinkhorn_S2": sink_scores,
        "elapsed_sec": time.perf_counter() - t_wall,
        "allow_kaggle_submit": False,
    }
    (OUT / "mice1_fold0_results.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print("\n=== Forward-V1 mice1 Fold-0 FULL TABLE (vectorized) ===", flush=True)
    print(json.dumps(table, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
