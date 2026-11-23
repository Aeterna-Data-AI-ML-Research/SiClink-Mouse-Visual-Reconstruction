#!/usr/bin/env python3
"""REAL mice1 Fold-0 SpikeDenoiser on MPS — glyph-major + mid-ckpt + fast ep120 eval.

Checkpoints every 30 epochs BEFORE eval. Skip heavy CPU OCF at ep60/90.
Final ep120: 20-step DDIM, Contour-IoU medoid, official OCF only 340×.
ALLOW_KAGGLE_SUBMIT=False. Resume via --resume PATH.
"""
from __future__ import annotations

import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler, DDPMScheduler
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))
from siclink.features import apply_vst, count_matrix
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import rank_gauss_block

assert ALLOW_KAGGLE_SUBMIT is False
CROP = (slice(11, 54), slice(15, 53))
OUT = ROOT / "runs/solo_s1_ddpm"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
STEPS, N_EPOCHS, BS = 32, 120, 64
DDIM_STEPS = 20


def time_emb(t):
    f = torch.exp(-math.log(10000) * torch.arange(32, device=t.device) / 32)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.cos(), a.sin()], 1)


class ResFiLM(nn.Module):
    def __init__(self, cin, cout, emb=192):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.mod = nn.GroupNorm(8, cout), nn.Linear(emb, 2 * cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.mod(F.silu(e)).chunk(2, 1)
        h = self.n2(h) * (1 + s[:, :, None, None]) + b[:, :, None, None]
        return self.skip(x) + self.c2(F.silu(h))


class SpikeDenoiserUNet(nn.Module):
    def __init__(self, n_feat, width=48):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(64, 192), nn.SiLU(), nn.Linear(192, 192))
        self.spike = nn.Sequential(nn.Linear(n_feat, 256), nn.SiLU(), nn.Linear(256, 192))
        self.null = nn.Parameter(torch.zeros(192))
        self.in_conv = nn.Conv2d(2, width, 3, padding=1)
        self.e1 = ResFiLM(width, width)
        self.d1 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)
        self.e2 = ResFiLM(width * 2, width * 2)
        self.d2 = nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1)
        self.m1 = ResFiLM(width * 4, width * 4)
        self.m2 = ResFiLM(width * 4, width * 4)
        self.u2 = nn.Conv2d(width * 4 + width * 2, width * 2, 3, padding=1)
        self.dec2 = ResFiLM(width * 2, width * 2)
        self.u1 = nn.Conv2d(width * 2 + width, width, 3, padding=1)
        self.dec1 = ResFiLM(width, width)
        self.out = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, noisy, t, feat, sta, drop=None):
        emb = self.time(time_emb(t)) + self.spike(feat)
        if drop is not None:
            emb = torch.where(drop[:, None], self.null[None], emb)
        h = self.in_conv(torch.cat([noisy, sta], 1))
        h1 = self.e1(h, emb)
        h2 = self.e2(self.d1(h1), emb)
        h3 = self.m2(self.m1(self.d2(h2), emb), emb)
        u = F.interpolate(h3, scale_factor=2, mode="nearest")
        u = self.dec2(self.u2(torch.cat([u, h2], 1)), emb)
        u = F.interpolate(u, scale_factor=2, mode="nearest")
        return self.out(self.dec1(self.u1(torch.cat([u, h1], 1)), emb))


def extract_ut(block, bin_ms=5, t0=5, t1=45):
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    n_bins = flat.shape[1] // block.n_units
    cube = flat.reshape(len(block), block.n_units, n_bins)[:, :, t0:t1]
    return apply_vst(cube.reshape(len(block), -1), "anscombe").astype(np.float32)


def despeckle(img_u8, min_px=4):
    from scipy import ndimage
    lab, n = ndimage.label(img_u8 >= 128)
    out = img_u8.copy()
    for i in range(1, n + 1):
        if (lab == i).sum() < min_px:
            out[lab == i] = 0
    return out


def crisp_canvas(x01, thr=0.5):
    y = ((x01 >= thr).astype(np.uint8) * 255)
    canvas = np.zeros((64, 64), np.uint8); canvas[CROP] = y[CROP]
    return despeckle(canvas)


def calibrate_thr(samples01, target_ink=(0.17, 0.21), n=64):
    """Calibrate binarization threshold on seen train glyphs (no Val-S1 leak)."""
    best_t, best_err = 0.5, 1e9
    for t in np.linspace(0.35, 0.65, 31):
        inks = []
        for im in samples01[:n]:
            c = crisp_canvas(im, thr=float(t))
            crop = c[CROP]
            inks.append((crop >= 128).mean())
        m = float(np.mean(inks))
        err = 0.0 if target_ink[0] <= m <= target_ink[1] else min(abs(m - target_ink[0]), abs(m - target_ink[1]))
        if err < best_err:
            best_err, best_t = err, float(t)
    return best_t


@torch.no_grad()
def sample_k_ddim(model, sched_ddim, feat, sta, k=8, cfg=2.0, steps=DDIM_STEPS):
    """Batched DDIM sampling; feat/sta already on device."""
    model.eval()
    b = feat.shape[0]
    outs = []
    sched_ddim.set_timesteps(steps)
    for _ in range(k):
        x = torch.randn(b, 1, 64, 64, device=feat.device)
        for t in sched_ddim.timesteps:
            ts = torch.full((b,), int(t), device=feat.device, dtype=torch.long)
            vc = model(x, ts, feat, sta, drop=None)
            vu = model(x, ts, feat, sta, drop=torch.ones(b, dtype=torch.bool, device=feat.device))
            x = sched_ddim.step(vu + cfg * (vc - vu), t, x).prev_sample
        outs.append(((x[:, 0] + 1) * 0.5).clamp(0, 1).cpu().numpy())
    return np.stack(outs, 0)  # K,B,64,64


def contour_medoid(samples_k, thr=0.5):
    """± Contour-IoU medoid via OrientedContourBank (GPU/CPU), NOT pairwise official OCF."""
    from siclink.losses import OrientedContourBank
    bank = OrientedContourBank()
    best = []
    for i in range(samples_k.shape[1]):
        bins = np.stack([crisp_canvas(im, thr=thr) for im in samples_k[:, i]])
        with torch.no_grad():
            m = bank.magnitudes(torch.from_numpy((bins >= 128).astype(np.float32)[:, None]))
            m = m[:, :, CROP[0], CROP[1]].reshape(len(bins), -1)
            m = m / m.norm(dim=1, keepdim=True).clamp_min(1e-6)
            score = (m @ m.T).mean(1).numpy()
        best.append(bins[int(score.argmax())])
    return np.stack(best)


def save_ckpt(path, model, ema, opt, losses, nparam, ep):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "ema": {k: v.detach().cpu() for k, v in ema.items()},
        "opt": opt.state_dict(),
        "losses": losses,
        "nparam": nparam,
        "ep": ep,
    }, path)
    print(f"saved_ckpt {path} ep={ep}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", type=str, default="", help="path to epXXX.pt")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    data = resolve_official_root(cache_tmp=True)
    proto = build_fold_protocol(data, fold=0, seed=0)
    bin_pics = binarize_glyphs(proto["pictures"])
    seen = np.array(sorted({int(it["target"]) for it in proto["val_s2"] if it["mouse"] == "mice1"}), np.int64)
    assert len(seen) == 2408
    g2i = {int(g): i for i, g in enumerate(seen)}
    X_bin = torch.from_numpy(((bin_pics[seen] >= 128).astype(np.float32) * 2 - 1)[:, None])  # CPU RAM
    train_sess = sorted(proto["train_sessions"])
    U = proto["blocks"][f"mice1/{train_sess[0]}"].n_units
    Tbins = 40
    S_list = [[[] for _ in range(2408)] for _ in train_sess]
    for block in proto["blocks"].values():
        if block.mouse != "mice1" or block.session not in train_sess or block.targets is None:
            continue
        si = train_sess.index(block.session)
        rg = rank_gauss_block(extract_ut(block).reshape(len(block), -1)).reshape(len(block), U, Tbins)
        for it in proto["train_fit"]:
            if it["mouse"] != "mice1" or it["session"] != block.session:
                continue
            gi = g2i.get(int(it["target"]))
            if gi is None:
                continue
            for m in it["members"][:3]:
                S_list[si][gi].append(rg[m.sample_index])
    S_grouped = np.zeros((2408, 9, U, Tbins), np.float32)
    for gi in range(2408):
        vecs = []
        for si in range(3):
            reps = S_list[si][gi]
            while len(reps) < 3 and reps:
                reps.append(reps[-1])
            vecs.extend(reps[:3] if reps else [np.zeros((U, Tbins), np.float32)] * 3)
        S_grouped[gi] = np.stack(vecs[:9])

    rate_mean = S_grouped.mean(1)
    w = np.abs(rate_mean.mean(-1))
    small = np.stack([np.array(Image.fromarray(p).resize((16, 16), Image.BILINEAR)) for p in bin_pics[seen]])
    small = (small >= 128).astype(np.float32)
    sta_u = np.zeros((U, 16, 16), np.float64)
    for u in range(U):
        sta_u[u] = (w[:, u:u+1, None] * small).sum(0) / (w[:, u].sum() + 1e-6)
    sta_u = sta_u.astype(np.float32)

    def sta_map_for(feat_u):
        ww = np.abs(feat_u)[..., None, None]
        sm = (sta_u[None] * ww).sum(1) / (ww.sum(1) + 1e-6)
        out = []
        for i in range(len(sm)):
            mx = float(sm[i].max()) + 1e-6
            im = Image.fromarray((np.clip(sm[i], 0, mx) / mx * 255).astype(np.uint8))
            out.append(np.array(im.resize((64, 64), Image.BILINEAR)).astype(np.float32) / 255.0)
        return np.stack(out)[:, None]

    print(f"X_bin={tuple(X_bin.shape)} S_grouped={S_grouped.shape} device={DEVICE}", flush=True)
    n_feat = U * Tbins + 1
    model = SpikeDenoiserUNet(n_feat=n_feat, width=48).to(DEVICE)
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert nparam >= 300_000, nparam
    print(f"trainable_params={nparam} batches/epoch={(2408+BS-1)//BS}", flush=True)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sched = DDPMScheduler(num_train_timesteps=STEPS, beta_schedule="squaredcos_cap_v2",
                          prediction_type="v_prediction", clip_sample=True)
    sched_ddim = DDIMScheduler(num_train_timesteps=STEPS, beta_schedule="squaredcos_cap_v2",
                               prediction_type="v_prediction", clip_sample=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    crop_mask = torch.zeros(1, 1, 64, 64, device=DEVICE); crop_mask[:, :, CROP[0], CROP[1]] = 1.0
    losses = []
    start_ep = 1

    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        ema = {k: v.to(DEVICE) for k, v in ck["ema"].items()}
        try:
            opt.load_state_dict(ck["opt"])
        except Exception as e:
            print(f"opt_load_warn {e}", flush=True)
        losses = list(ck["losses"])
        start_ep = int(ck["ep"]) + 1
        print(f"resumed {args.resume} next_ep={start_ep} last_loss={losses[-1]:.5f}", flush=True)

    if not args.eval_only:
        for ep in range(start_ep, N_EPOCHS + 1):
            model.train()
            order = torch.randperm(2408)
            tot, n = 0.0, 0
            t_ep = time.perf_counter()
            for s in range(0, 2408, BS):
                idx = order[s : s + BS].numpy()
                B = len(idx)
                K = int(np.random.choice([9, 12, 16, 20]))
                pool = S_grouped[idx]
                pick = np.random.randint(0, 9, size=(B, K))
                gathered = np.take_along_axis(pool, pick[:, :, None, None], axis=1).mean(1)
                feat = np.concatenate([gathered.reshape(B, -1), np.full((B, 1), np.log(K), np.float32)], 1)
                sta = sta_map_for(gathered.mean(-1))
                feat_t = torch.from_numpy(feat).to(DEVICE)
                sta_t = torch.from_numpy(sta).to(DEVICE)
                img = X_bin[torch.from_numpy(idx)].to(DEVICE)
                tt = torch.randint(0, STEPS, (B,), device=DEVICE)
                noise = torch.randn_like(img)
                xt = sched.add_noise(img, noise, tt)
                a = sched.alphas_cumprod.to(DEVICE)[tt].view(B, 1, 1, 1)
                v = a.sqrt() * noise - (1 - a).sqrt() * img
                drop = torch.rand(B, device=DEVICE) < 0.10
                pred = model(xt, tt, feat_t, sta_t, drop=drop)
                loss = ((pred - v).pow(2) * crop_mask).sum() / crop_mask.sum() / B
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    for k, vv in model.state_dict().items():
                        ema[k].mul_(0.995).add_(vv, alpha=0.005)
                tot += float(loss.item()) * B; n += B
            losses.append(tot / max(n, 1))
            if ep % 15 == 0 or ep == 1 or ep == start_ep:
                print(f"ep{ep:03d} vpred_mse={losses[-1]:.5f} epoch_sec={time.perf_counter()-t_ep:.2f}", flush=True)

            if ep in (30, 60, 90, 120):
                # ALWAYS save weights BEFORE any eval
                save_ckpt(OUT / f"ep{ep:03d}.pt", model, ema, opt, losses, nparam, ep)

            # Skip heavy mid evals — only fast score at ep120 (and optional light ep30)
            if ep == 30:
                print("ep030 ckpt saved — skipping heavy Val-S1 (resume uses fast ep120 eval)", flush=True)
            if ep != 120:
                continue

            # ---- Fast ep120 Val-S1 ----
            bak = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema, strict=True)
            s1 = [it for it in proto["val_s1"] if it["mouse"] == "mice1"]
            assert len(s1) == 340
            # cache session flats once
            sess_rg = {}
            for block in proto["blocks"].values():
                if block.mouse != "mice1" or block.targets is None:
                    continue
                sess_rg[block.session] = rank_gauss_block(
                    extract_ut(block).reshape(len(block), -1)
                ).reshape(len(block), U, Tbins)
            Fe, St, yt = [], [], []
            for it in s1:
                vecs = []
                for m in it["members"]:
                    sess = m.block_key.split("/", 1)[1]
                    vecs.append(sess_rg[sess][m.sample_index])
                V = np.stack(vecs)
                pick = np.random.default_rng(int(it["target"])).choice(len(V), size=min(16, len(V)), replace=False)
                gathered = V[pick].mean(0)
                feat = np.concatenate([gathered.reshape(-1), [np.log(len(pick))]])
                Fe.append(feat); St.append(sta_map_for(gathered.mean(-1)[None])[0]); yt.append(int(it["target"]))
            Fe = np.stack(Fe).astype(np.float32); St = np.stack(St).astype(np.float32); yt = np.asarray(yt)

            # thr calib on seen train (first 64 glyphs, K=1 cheap sample)
            calib_idx = np.arange(64)
            pool = S_grouped[calib_idx]
            gathered = pool.mean(1)
            feat_c = np.concatenate([gathered.reshape(64, -1), np.full((64, 1), np.log(9), np.float32)], 1)
            sta_c = sta_map_for(gathered.mean(-1))
            samp_c = sample_k_ddim(model, sched_ddim,
                                   torch.from_numpy(feat_c).to(DEVICE),
                                   torch.from_numpy(sta_c).to(DEVICE), k=1, cfg=2.0, steps=DDIM_STEPS)
            thr = calibrate_thr(samp_c[0], n=64)
            print(f"calib_thr={thr:.3f}", flush=True)

            preds = []
            all_k = []
            bs_eval = 32
            for i in range(0, 340, bs_eval):
                f = torch.from_numpy(Fe[i:i+bs_eval]).to(DEVICE)
                s = torch.from_numpy(St[i:i+bs_eval]).to(DEVICE)
                sk = sample_k_ddim(model, sched_ddim, f, s, k=8, cfg=2.0, steps=DDIM_STEPS)
                all_k.append(sk)
                preds.append(contour_medoid(sk, thr=thr))
            pred_u8 = np.concatenate(preds, 0)
            samples_k = np.concatenate(all_k, 1)  # K,340,64,64
            np.savez_compressed(OUT / "ep120_samples_k8.npz", samples=samples_k, yt=yt, thr=thr)

            from src.ocf.score import score as ocf_score
            scores = [float(ocf_score((pred_u8[i] / 255.0)[None], (bin_pics[yt[i]] >= 128)[None], device="cpu")[0])
                      for i in range(340)]
            mean_ocf = float(np.mean(scores))
            print(f"EVAL ep120 Val-S1 n=340 mean_ocf={mean_ocf:.3f} (official OCF ×340 only)", flush=True)
            np.savez_compressed(OUT / "ep120_scores.npz", scores=np.array(scores), yt=yt, ocf=mean_ocf)

            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(2, 16, figsize=(16, 3))
            for j in range(16):
                ax[0, j].imshow(bin_pics[yt[j]], cmap="gray", vmin=0, vmax=255); ax[0, j].axis("off")
                ax[1, j].imshow(pred_u8[j], cmap="gray", vmin=0, vmax=255); ax[1, j].axis("off")
            fig.tight_layout(); fig.savefig(OUT / "solo_s1_ddpm_ep120_grid.png", dpi=120); plt.close()
            model.load_state_dict(bak, strict=True)

        assert losses[-1] < losses[0]
        save_ckpt(OUT / "mice1_fold0.pt", model, ema, opt, losses, nparam, len(losses))

    out = {
        "device": str(DEVICE), "nparam": nparam, "vectorized": True, "train_glyphs": 2408,
        "ddim_steps": DDIM_STEPS, "ckpt_every": 30, "skip_mid_ocf_eval": True,
        "losses_every_15": {f"ep{e}": losses[e - 1] for e in range(15, len(losses) + 1, 15) if e <= len(losses)},
        "elapsed_sec": time.perf_counter() - t0, "allow_kaggle_submit": False,
    }
    if (OUT / "ep120_scores.npz").exists():
        out["val_s1_ocf_ep120"] = float(np.load(OUT / "ep120_scores.npz")["ocf"])
    (OUT / "mice1_fold0_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== SpikeDenoiser TABLE ===", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
