#!/usr/bin/env python3
"""exp08 — zero-cloud Forward-V1 × champ (exp03) fuse on Mac MPS.

Pipeline (mice1 Fold-0 already proven in audit_fuse):
  1) Train / load glyph-major Forward-V1 (≥300k params, full fold, no proxies)
  2) Build Z_fwd for Val-S1/S2/S3
  3) Row-z fuse with Z_exp03 at fixed w∈{0.25,0.35} (no Val-tuned sweep)
  4) Inductive CSLS+MBR vs transductive square Sinkhorn (S2 one block; S3 3×2408)
  5) Report per-task + equal-mean; ALLOW_KAGGLE_SUBMIT=False

Usage:
  python -u scripts/run_exp08_fwd_champ_fuse.py --mouse mice1 --fold 0
  python -u scripts/run_exp08_fwd_champ_fuse.py --all   # both mice × both folds
"""
from __future__ import annotations

import argparse, json, time
from collections import defaultdict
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
from siclink.ocf_bank import csls_debias, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import rank_gauss_block

assert ALLOW_KAGGLE_SUBMIT is False
CROP = (slice(11, 54), slice(15, 53))
OUT = ROOT / "runs/exp08_fwd_fuse"
HYBRID = ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
N_EPOCHS, BS = 80, 64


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
    def __init__(self, n_units, n_sess=3, t_bins=40, width=64):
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
        torch.nn.init.ones_(self.sess_g.weight)
        torch.nn.init.zeros_(self.sess_b.weight)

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


def extract_cubes(block, bin_ms=5, t0=5, t1=45):
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    n_bins = flat.shape[1] // block.n_units
    cube = flat.reshape(len(block), block.n_units, n_bins)[:, :, t0:t1]
    return apply_vst(cube.reshape(len(block), -1), "anscombe").reshape(len(block), block.n_units, t1 - t0)


def stable_sinkhorn(Zi, eps, n_iter=60):
    Z = Zi.astype(np.float64) / max(eps, 1e-4)
    Z -= Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    P *= min(P.shape) / max(P.sum(), 1e-12)
    for _ in range(n_iter):
        P /= P.sum(1, keepdims=True).clip(1e-12)
        P /= P.sum(0, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def ocf_ids(S, pred, y):
    return float(S[np.asarray(pred, np.int64), np.asarray(y, np.int64)].mean())


def run_one(mouse: str, fold: int) -> dict:
    t0 = time.perf_counter()
    out_dir = OUT / f"fold{fold}_{mouse}"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = resolve_official_root(cache_tmp=True)
    foldp = build_fold_protocol(data, fold=fold, seed=0)
    bin_pics = binarize_glyphs(foldp["pictures"])
    S = np.load(HYBRID)["S"].astype(np.float32)
    np.fill_diagonal(S, 100.0)
    assert (S[~np.eye(2748, dtype=bool)] > 0).all()

    train_sess = sorted(foldp["train_sessions"])
    assert len(train_sess) == 3
    sess_ids = {s: i for i, s in enumerate(train_sess)}
    seen = np.array(sorted({int(it["target"]) for it in foldp["val_s2"] if it["mouse"] == mouse}), np.int64)
    n_seen = len(seen)
    # full fold sizes differ by mouse slightly? protocol uses 2408 for both typically
    g2i = {int(g): i for i, g in enumerate(seen)}
    U = foldp["blocks"][f"{mouse}/{train_sess[0]}"].n_units
    print(f"=== exp08 {mouse} fold{fold} seen={n_seen} U={U} device={DEVICE} ===", flush=True)

    # Y_grouped
    Yg = np.full((n_seen, 3, 3, U, 40), np.nan, np.float32)
    for block in foldp["blocks"].values():
        if block.mouse != mouse or block.session not in sess_ids or block.targets is None:
            continue
        si = sess_ids[block.session]
        cube = extract_cubes(block)
        flat = rank_gauss_block(cube.reshape(len(cube), -1)).reshape(cube.shape)
        for it in foldp["train_fit"]:
            if it["mouse"] != mouse or it["session"] != block.session:
                continue
            gi = g2i.get(int(it["target"]))
            if gi is None:
                continue
            for r, m in enumerate(it["members"][:3]):
                Yg[gi, si, r] = flat[m.sample_index]
    for gi in range(n_seen):
        for si in range(3):
            good = [Yg[gi, si, rr] for rr in range(3) if not np.isnan(Yg[gi, si, rr]).any()]
            for r in range(3):
                if np.isnan(Yg[gi, si, r]).any():
                    Yg[gi, si, r] = good[0] if good else 0.0

    g13 = build_glyph13(bin_pics, DEVICE)
    X_glyph = torch.from_numpy(g13[seen]).half()
    Y_grouped = torch.from_numpy(Yg).half()
    del g13

    # reuse solo_forward_v1 ckpt for mice1 fold0 if present
    solo_ckpt = ROOT / "runs/solo_forward_v1/mice1_fold0.pt"
    ckpt_path = out_dir / "fwd.pt"
    model = ForwardV1Real(n_units=U).to(DEVICE)
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert nparam >= 300_000, nparam

    reuse = mouse == "mice1" and fold == 0 and solo_ckpt.exists()
    if reuse:
        ck = torch.load(solo_ckpt, map_location="cpu")
        model.load_state_dict(ck["model"])
        losses = list(ck["losses"])
        print(f"reused solo_forward_v1 ckpt nparam={nparam} last_loss={losses[-1]:.5f}", flush=True)
        torch.save({"model": model.state_dict(), "losses": losses, "nparam": nparam}, ckpt_path)
    elif ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ck["model"])
        losses = list(ck["losses"])
        print(f"loaded {ckpt_path} last_loss={losses[-1]:.5f}", flush=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)
        losses = []
        for ep in range(1, N_EPOCHS + 1):
            model.train()
            order = torch.randperm(n_seen)
            tot, n = 0.0, 0
            t_ep = time.perf_counter()
            for s in range(0, n_seen, BS):
                idx = order[s : s + BS]
                xb = X_glyph[idx].float().to(DEVICE)
                yb = Y_grouped[idx].float().to(DEVICE)
                h = model.encode_base(xb)
                sess = torch.arange(3, device=DEVICE)
                gain = model.sess_g(sess).view(1, 3, 1, U, 1)
                bias = model.sess_b(sess).view(1, 3, 1, U, 1)
                pred = h[:, None, None, :, :] * gain + bias
                pred_r = pred.repeat(1, 1, 3, 1, 1)
                loss_l1 = F.smooth_l1_loss(pred_r, yb)
                y_proto = yb.mean(dim=2)
                cos = 1 - F.cosine_similarity(pred[:, :, 0].flatten(2), y_proto.flatten(2), dim=2).mean()
                loss = loss_l1 + 0.1 * cos
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss.item()) * len(idx); n += len(idx)
            sched.step()
            losses.append(tot / max(n, 1))
            if ep in (1, 20, 40, 60, 80):
                print(f"  ep{ep:03d} loss={losses[-1]:.5f} sec={time.perf_counter()-t_ep:.1f}", flush=True)
        assert losses[-1] < losses[0]
        torch.save({"model": model.state_dict(), "losses": losses, "nparam": nparam}, ckpt_path)

    # Yhat
    model.eval()
    with torch.no_grad():
        h_all = [model.encode_base(X_glyph[s : s + BS].float().to(DEVICE)) for s in range(0, n_seen, BS)]
        h_base = torch.cat(h_all, 0)
        preds = [model.apply_session(h_base, torch.full((n_seen,), si, device=DEVICE, dtype=torch.long)) for si in range(3)]
        Yhat = torch.stack(preds, 0).mean(0).cpu().numpy().astype(np.float32)

    # residual PCA
    resid = []
    for gi in range(n_seen):
        a = Yg[gi].reshape(9, U, 40)
        resid.append(a - a.mean(0, keepdims=True))
    R = np.concatenate(resid, 0).reshape(-1, U * 40)
    _, _, Vt = np.linalg.svd((R - R.mean(0)).astype(np.float64), full_matrices=False)
    P = Vt[: min(512, Vt.shape[0])].T.astype(np.float32)

    def proj(z):
        z2 = z.reshape(len(z), -1)
        return (z2 - z2.mean(0)) @ P

    def logits(Q):
        Qn = (Q - Q.mean(0)) / (Q.std(0) + 1e-6) * (Yhat.std(0) + 1e-6) + Yhat.mean(0)
        Qp, Hp = proj(Qn), proj(Yhat)
        Qp /= np.linalg.norm(Qp, axis=1, keepdims=True) + 1e-8
        Hp /= np.linalg.norm(Hp, axis=1, keepdims=True) + 1e-8
        return (Qp @ Hp.T).astype(np.float32)

    sess_flat = {}
    for block in foldp["blocks"].values():
        if block.mouse != mouse or block.targets is None:
            continue
        sess_flat[block.session] = rank_gauss_block(
            extract_cubes(block).reshape(len(block), -1)
        ).reshape(len(block), U, 40)

    def pool(items):
        Q, yt, sess = [], [], []
        for it in items:
            vecs = [sess_flat[m.session][m.sample_index] for m in it["members"]]
            Q.append(np.stack(vecs).mean(0))
            yt.append(int(it["target"]))
            sess.append(it.get("session") or it["members"][0].session)
        return np.stack(Q).astype(np.float32), np.asarray(yt, np.int64), sess

    expected = {"S1": 340, "S2": n_seen, "S3": n_seen * 3}
    c2i = {int(g): i for i, g in enumerate(seen)}
    results = {"mouse": mouse, "fold": fold, "nparam": nparam, "n_seen": n_seen,
               "device": str(DEVICE), "allow_kaggle_submit": False, "losses_tail": losses[-1]}
    z_cache = ROOT / ".cache_tmp" / "exp08_oof_z"
    z_cache.mkdir(parents=True, exist_ok=True)

    for task, key in (("val_s1", "S1"), ("val_s2", "S2"), ("val_s3", "S3")):
        items = [it for it in foldp[task] if it["mouse"] == mouse]
        Q, yt, sess_list = pool(items)
        assert len(Q) == expected[key], (mouse, fold, key, len(Q), expected[key])
        L = logits(Q)
        np.savez_compressed(z_cache / f"fold{fold}__{mouse}__{key}.npz", Z=L.astype(np.float16), y=yt, classes=seen)

        # champ OOF
        zc_path = ROOT / f".cache_tmp/exp03_oof_cache/fold{fold}__{mouse}__{key}.npz"
        if not zc_path.exists():
            print(f"  WARN missing {zc_path} — skip fuse for {key}", flush=True)
            continue
        zc = np.load(zc_path)
        Z_champ = zc["Z_exp03"].astype(np.float32)
        classes = zc["classes"].astype(np.int64)
        assert np.array_equal(classes, seen), (key, "class mismatch")
        assert Z_champ.shape == L.shape

        Zc, Zf = row_zscore(Z_champ), row_zscore(L)
        hub = Z_champ.mean(0)
        tau = 0.75 if key == "S1" else 0.5
        task_out = {"n": len(Q), "inductive": {}, "transductive": {}}
        for w in (0.25, 0.35):
            Z = (1 - w) * Zc + w * Zf
            Zi = row_zscore(csls_debias(Z, beta=0.25, hub_means=hub))
            pred_top = seen[Zi.argmax(1)]
            pred_mbr = mbr_select(Zi, S, gallery_ids=seen, tau=tau, top_m=32)
            yt_i = np.array([c2i.get(int(t), -1) for t in yt])
            top1 = float(np.mean([(yt_i[i] >= 0) and (yt_i[i] == Zi[i].argmax()) for i in range(len(yt))]))
            task_out["inductive"][f"w={w}"] = {
                "tag": "inductive", "w": w, "top1": top1,
                "ocf_top1": ocf_ids(S, pred_top, yt),
                "ocf_mbr": ocf_ids(S, pred_mbr, yt),
                "tau": tau, "csls_beta": 0.25,
                "w_note": "fixed; no Val-tuned sweep",
            }
            print(f"  {key} IND w={w} ocf_mbr={task_out['inductive'][f'w={w}']['ocf_mbr']:.3f} top1={top1:.4f}", flush=True)

        # transductive square Sinkhorn
        if key == "S2":
            Zi = row_zscore(0.65 * Zc + 0.35 * Zf)
            assert Zi.shape[0] == Zi.shape[1] == n_seen
            for eps in (0.04, 0.08, 0.15):
                Post = stable_sinkhorn(Zi, eps=eps)
                pred = seen[Post.argmax(1)]
                pred_m = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=seen, tau=1.0, top_m=32)
                task_out["transductive"][f"eps={eps}"] = {
                    "tag": "transductive", "eps": eps, "w": 0.35,
                    "ocf_top": ocf_ids(S, pred, yt), "ocf_mbr": ocf_ids(S, pred_m, yt),
                    "shape": f"{n_seen}x{n_seen}",
                }
                print(f"  {key} TD eps={eps} ocf_mbr={task_out['transductive'][f'eps={eps}']['ocf_mbr']:.3f}", flush=True)
        elif key == "S3":
            Zi = row_zscore(0.65 * Zc + 0.35 * Zf)
            by = defaultdict(list)
            for i, s in enumerate(sess_list):
                by[s].append(i)
            assert len(by) == 3
            for eps in (0.04, 0.08, 0.15):
                preds = np.zeros(len(yt), np.int64)
                preds_m = np.zeros(len(yt), np.int64)
                for s, idxs in by.items():
                    idxs = np.asarray(idxs, np.int64)
                    assert len(idxs) == n_seen
                    Post = stable_sinkhorn(Zi[idxs], eps=eps)
                    preds[idxs] = seen[Post.argmax(1)]
                    preds_m[idxs] = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=seen, tau=1.0, top_m=32)
                task_out["transductive"][f"eps={eps}"] = {
                    "tag": "transductive", "eps": eps, "w": 0.35,
                    "ocf_top": ocf_ids(S, preds, yt), "ocf_mbr": ocf_ids(S, preds_m, yt),
                    "shape": f"3x[{n_seen}x{n_seen}]",
                }
                print(f"  {key} TD eps={eps} ocf_mbr={task_out['transductive'][f'eps={eps}']['ocf_mbr']:.3f}", flush=True)
        else:
            task_out["transductive"] = {"note": "S1 rectangular — square Sinkhorn N/A"}

        results[key] = task_out

    # equal means
    if all(k in results for k in ("S1", "S2", "S3")):
        for w in (0.25, 0.35):
            em = np.mean([results[k]["inductive"][f"w={w}"]["ocf_mbr"] for k in ("S1", "S2", "S3")])
            results[f"equal_mean_inductive_w{w}"] = float(em)
            print(f"  EQUAL_MEAN inductive w={w}: {em:.3f}", flush=True)

    results["elapsed_sec"] = time.perf_counter() - t0
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: results[k] for k in results if k.startswith("equal") or k in ("S1", "S2", "S3", "elapsed_sec")}, indent=2), flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mouse", default="mice1")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("mice1", 0), ("mice1", 1), ("mice2", 0), ("mice2", 1)] if args.all else [(args.mouse, args.fold)]
    summary = {"allow_kaggle_submit": False, "cloud": False, "jobs": []}
    for mouse, fold in jobs:
        summary["jobs"].append(run_one(mouse, fold))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== EXP08 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2)[:4000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
