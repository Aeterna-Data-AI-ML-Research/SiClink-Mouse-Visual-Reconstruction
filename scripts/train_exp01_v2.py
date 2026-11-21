#!/usr/bin/env python3
"""Train exp01_v2 leak-free residual ST bi-encoder (Fold-0).

Demo:     caffeinate -dimsu python scripts/train_exp01_v2.py
Official: caffeinate -dimsu python scripts/train_exp01_v2.py --official

ALLOW_KAGGLE_SUBMIT stays False. All caches on .cache_tmp (volume).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import compact_v1_features  # noqa: E402
from siclink.losses import OrientedContourLoss  # noqa: E402
from siclink.metrics import equal_mean, eval_ocf_uint8  # noqa: E402
from siclink.models.exp01_v2 import Exp01V2BiEncoder, Exp01V2Config, apply_train_augs  # noqa: E402
from siclink.paths import (  # noqa: E402
    ALLOW_KAGGLE_SUBMIT,
    ensure_volume_tmpdir,
    load_paths,
    resolve_official_root,
)
from siclink.postprocess import ACTIVE_CROP, PostParams, apply_postprocess, binarize_glyphs  # noqa: E402
from siclink.st_features import (  # noqa: E402
    build_session_cube_cache,
    crop_glyphs01,
    gather_group_trials,
    load_cube_cache,
    save_cube_cache,
)
from siclink.validation import build_fold_protocol, make_inner_calib  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

R0, R1, C0, C1 = ACTIVE_CROP


def _import_exp00_helpers():
    import importlib.util

    path = ROOT / "scripts" / "run_exp00_v2.py"
    spec = importlib.util.spec_from_file_location("run_exp00_v2", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class GroupDataset(Dataset):
    """One item = (mouse, session, glyph) group with same-session members."""

    def __init__(self, groups: list[dict], cache: dict, glyph_to_fit_i: dict, *, seed: int = 0):
        self.groups = groups
        self.cache = cache
        self.glyph_to_fit_i = glyph_to_fit_i
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        g = self.groups[i]
        members = g["members"]
        # k ~ {1,2,3} or bootstrap {4,20} with small Poisson jitter
        u = self.rng.random()
        if u < 0.7:
            k = int(self.rng.choice([1, 2, 3]))
            boot = False
        else:
            base = int(self.rng.choice([4, 20]))
            jitter = int(self.rng.poisson(0.5))
            k = max(1, base + (jitter if self.rng.random() < 0.5 else -jitter))
            boot = True
        trials = gather_group_trials(self.cache, members, k=k, rng=self.rng, bootstrap=boot)
        # pad/truncate to fixed K_max=20 for batching — use dynamic via collate
        return {
            "trials": trials,  # (k,N,50)
            "glyph": int(g["target"]),
            "fit_i": int(self.glyph_to_fit_i[int(g["target"])]),
            "k": k,
        }


def collate_pad(batch):
    n_units = batch[0]["trials"].shape[1]
    ks = [b["k"] for b in batch]
    k_max = max(ks)
    B = len(batch)
    trials = np.zeros((B, k_max, n_units, 50), dtype=np.float32)
    mask = np.zeros((B, k_max), dtype=np.float32)
    for i, b in enumerate(batch):
        k = b["k"]
        trials[i, :k] = b["trials"][:k]
        mask[i, :k] = 1.0
    return {
        "trials": torch.from_numpy(trials),
        "mask": torch.from_numpy(mask),
        "glyph": torch.tensor([b["glyph"] for b in batch], dtype=torch.long),
        "fit_i": torch.tensor([b["fit_i"] for b in batch], dtype=torch.long),
        "k": torch.tensor(ks, dtype=torch.long),
    }


def encode_masked(model: Exp01V2BiEncoder, trials: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """trials (B,K,N,T), mask (B,K) → z (B,d) using only valid trials."""
    b, k, n, t = trials.shape
    z_all = model.brain(trials.reshape(b * k, n, t)).view(b, k, -1)
    # mask-aware attention
    logits = model.trial_attn(z_all).squeeze(-1)
    logits = logits.masked_fill(mask < 0.5, -1e9)
    w = torch.softmax(logits, dim=-1)
    k_eff = mask.sum(1).clamp_min(1.0)
    z_bar = (w.unsqueeze(-1) * z_all).sum(1) / k_eff.unsqueeze(1).sqrt()
    return F.normalize(z_bar, dim=-1)


@torch.no_grad()
def set_svd_anchor(model, cache, groups, device, d_trial: int):
    """Fit ridge/SVD linear crop predictor from mean trial embedding proxy (compact mean)."""
    # Use mean over available members flattened as (N*50) PCA→d then SVD to crop — fast anchor
    xs, ys = [], []
    for g in groups[: min(4000, len(groups))]:
        members = g["members"]
        key = members[0].block_key
        idxs = [m.sample_index for m in members]
        cube = cache[key]["cube"][idxs].mean(0)  # (N,50)
        xs.append(cube.reshape(-1))
        ys.append(int(g["target"]))
    X = np.stack(xs).astype(np.float32)
    # project to d_trial via PCA
    Xc = X - X.mean(0, keepdims=True)
    # randomized thin SVD
    u, s, vt = np.linalg.svd(Xc, full_matrices=False)
    d = min(d_trial, vt.shape[0])
    W_pca = vt[:d].T.astype(np.float32)  # (F,d)
    Z = Xc @ W_pca
    # crop targets
    # filled later by caller with bin crops
    return W_pca, Z, np.asarray(ys, dtype=np.int64)


def fit_svd_stroke(model, Z, y, crops01, device):
    """Z (n,d) → crop logits via least squares; set on model.stroke."""
    Y = crops01[y, 0].reshape(len(y), -1).astype(np.float32)  # (n, H*W)
    # ridge
    d = Z.shape[1]
    A = Z.T @ Z + 1e2 * np.eye(d, dtype=np.float32)
    B = Z.T @ Y
    W = np.linalg.solve(A, B).astype(np.float32)  # (d, pix)
    b = Y.mean(0) - Z.mean(0) @ W
    model.stroke.set_svd_anchor(torch.from_numpy(W).to(device), torch.from_numpy(b.astype(np.float32)).to(device))


@torch.no_grad()
def inner_calib_telemetry(model, cache, calib_groups, crops_t, fit_ids, device, max_n=160):
    """Fast MPS telemetry: retrieval rank + soft contour proxy (no CPU OCF)."""
    model.eval()
    if not calib_groups:
        return {"ret_top1": 0.0, "contour_iou": 0.0}
    rng = np.random.default_rng(0)
    groups = calib_groups
    if len(groups) > max_n:
        idx = rng.choice(len(groups), size=max_n, replace=False)
        groups = [groups[i] for i in idx]
    zs, ys, ks = [], [], []
    for g in groups:
        trials = gather_group_trials(cache, g["members"], k=min(4, len(g["members"])), rng=rng, bootstrap=False)
        # pad to 4
        k = trials.shape[0]
        pad = np.zeros((4, trials.shape[1], 50), np.float32)
        pad[:k] = trials
        mask = np.zeros(4, np.float32)
        mask[:k] = 1
        zt = torch.from_numpy(pad)[None].to(device)
        mt = torch.from_numpy(mask)[None].to(device)
        z = encode_masked(model, zt, mt)
        zs.append(z)
        ys.append(int(g["target"]))
        ks.append(k)
    z = torch.cat(zs, 0)
    y = torch.tensor(ys, device=device, dtype=torch.long)
    v_all = model.glyph(crops_t)
    # score only fit+calib gallery (= seen) via all crops; metrics on true id
    scale = model.log_scale.exp().clamp(1, 100)
    sim = scale * (z @ v_all.t())
    top1 = (sim.argmax(1) == y).float().mean().item()
    logits = model.stroke(z)
    tgt = crops_t[y]
    p = torch.sigmoid(logits)
    # cheap soft IoU on pixels (not oriented) for speed
    inter = torch.minimum(p, tgt).flatten(1).sum(1)
    union = (p + tgt - torch.minimum(p, tgt)).flatten(1).sum(1)
    iou = (inter / (union + 1e-5)).mean().item()
    return {"ret_top1": float(top1), "contour_iou": float(iou), "n": len(groups)}


def logits_to_full_u8(logits_crop: torch.Tensor, params: PostParams) -> np.ndarray:
    cont = torch.zeros(logits_crop.size(0), 64, 64, device=logits_crop.device)
    cont[:, R0:R1, C0:C1] = torch.sigmoid(logits_crop[:, 0])
    arr = cont.detach().cpu().numpy()
    return apply_postprocess(arr, params)


def tune_post_on_calib(model, cache, calib_groups, bin_pics, device, fallback_groups=None):
    model.eval()
    rng = np.random.default_rng(1)
    groups = list(calib_groups)
    if not groups and fallback_groups:
        # demo / tiny splits: never empty-tune; use a few fit groups as last resort
        groups = list(fallback_groups)[: min(16, len(fallback_groups))]
    if not groups:
        return PostParams("soft_ramp", lo=0.25, hi=0.65), 0.0
    groups = groups[: min(128, len(groups))]
    logits_list, gts = [], []
    for g in groups:
        trials = gather_group_trials(cache, g["members"], k=4, rng=rng, bootstrap=True)
        k = trials.shape[0]
        pad = np.zeros((4, trials.shape[1], 50), np.float32)
        mask = np.zeros(4, np.float32)
        pad[:k] = trials
        mask[:k] = 1
        z = encode_masked(model, torch.from_numpy(pad)[None].to(device), torch.from_numpy(mask)[None].to(device))
        logits_list.append(model.stroke(z).cpu())
        gts.append(bin_pics[int(g["target"])])
    logits = torch.cat(logits_list, 0)
    gt = np.stack(gts)
    best, best_sc = PostParams("soft_ramp", lo=0.25, hi=0.65), -1.0
    for lo, hi in ((0.2, 0.6), (0.25, 0.65), (0.3, 0.7)):
        for name, theta in (("soft_ramp", None), ("hard", 0.45), ("hard_morph", 0.45)):
            p = PostParams(name, theta=theta or 0.45, lo=lo, hi=hi, min_px=3)
            pred = logits_to_full_u8(logits.to(device), p)
            sc = float(eval_ocf_uint8(pred, gt, device="cpu", batch_size=32).mean())
            if sc > best_sc:
                best, best_sc = p, sc
    return best, best_sc


@torch.no_grad()
def evaluate_fold_ocf(
    model,
    cache,
    proto,
    bin_pics,
    crops_t,
    post: PostParams,
    device,
    *,
    mouse: str,
    max_ocf: dict | None = None,
    ocf_memo: dict | None = None,
):
    """Single official OCF pass for one mouse."""
    model.eval()
    max_ocf = max_ocf or {"S1": 340, "S2": 400, "S3": 400}
    ocf_memo = ocf_memo if ocf_memo is not None else {}
    rng = np.random.default_rng(0 if mouse == "mice1" else 1)
    scores = {}
    acc = {}
    v_all = model.glyph(crops_t)
    scale = model.log_scale.exp().clamp(1, 100)
    for tname, items_all in (("S1", proto["val_s1"]), ("S2", proto["val_s2"]), ("S3", proto["val_s3"])):
        items = [it for it in items_all if it["mouse"] == mouse]
        # T physics
        T = 20 if tname == "S1" else (4 if tname == "S2" else 1)
        # accuracy on full (retrieval) for S2/S3
        zs, ys = [], []
        for it in items:
            members = it["members"]
            k = min(T, max(1, len(members)))
            boot = T > len(members)
            trials = gather_group_trials(cache, members, k=k, rng=rng, bootstrap=boot)
            # if T>k pad by bootstrap already handled
            if trials.shape[0] < T and tname != "S3":
                trials = gather_group_trials(cache, members, k=T, rng=rng, bootstrap=True)
            k = trials.shape[0]
            pad = np.zeros((max(T, k), trials.shape[1], 50), np.float32)
            mask = np.zeros(pad.shape[0], np.float32)
            pad[:k] = trials[:k]
            mask[:k] = 1
            z = encode_masked(
                model,
                torch.from_numpy(pad)[None].to(device),
                torch.from_numpy(mask)[None].to(device),
            )
            zs.append(z)
            ys.append(int(it["target"]))
        z = torch.cat(zs, 0)
        y = np.asarray(ys, dtype=np.int64)
        sim = (scale * (z @ v_all.t())).detach().cpu().numpy()
        if tname in ("S2", "S3"):
            order = np.argsort(-sim, axis=1)
            top1 = order[:, 0]
            acc[tname] = {
                "top1_acc": float((top1 == y).mean()),
                "top5_acc": float((order[:, :5] == y[:, None]).any(1).mean()),
                "top20_acc": float((order[:, :20] == y[:, None]).any(1).mean()),
                "n": int(len(y)),
                "gallery": int(sim.shape[1]),
            }
        # OCF subset
        n_ocf = min(max_ocf[tname], len(items))
        idx = rng.choice(len(items), size=n_ocf, replace=False) if len(items) > n_ocf else np.arange(len(items))
        # decode: S1 stroke; S2/S3 top1 glyph
        if tname == "S1":
            pred = logits_to_full_u8(model.stroke(z[idx]), post)
            gt = bin_pics[y[idx]]
            sc = eval_ocf_uint8(pred, gt, device="cpu", batch_size=32)
            scores[tname] = float(sc.mean())
            scores[f"{tname}_n"] = int(n_ocf)
        else:
            top1 = sim[idx].argmax(1)
            from siclink.metrics import eval_ocf_uint8 as _ocf

            # memoized glyph-pair OCF via bank PNGs
            sc_list = []
            for p, g in zip(top1.tolist(), y[idx].tolist()):
                key = (int(p), int(g))
                if key not in ocf_memo:
                    ocf_memo[key] = float(_ocf(bin_pics[p][None], bin_pics[g][None], device="cpu")[0])
                sc_list.append(ocf_memo[key])
            scores[tname] = float(np.mean(sc_list))
            scores[f"{tname}_n"] = int(n_ocf)
    scores["equal_mean"] = equal_mean(scores["S1"], scores["S2"], scores["S3"])
    return scores, acc


def train_one_mouse(
    *,
    mouse: str,
    proto,
    cache,
    bin_pics,
    crops01,
    fit_glyphs,
    calib_glyphs,
    device,
    epochs: int,
    batch_size: int,
    out_dir: Path,
    demo: bool,
):
    fit_set = set(int(x) for x in fit_glyphs)
    calib_set = set(int(x) for x in calib_glyphs)
    groups_fit = [it for it in proto["train_fit"] if it["mouse"] == mouse and int(it["target"]) in fit_set]
    groups_calib = [it for it in proto["train_fit"] if it["mouse"] == mouse and int(it["target"]) in calib_set]
    # for calib telemetry also build S1-like single-session groups from train sessions
    if len(groups_fit) < 2:
        return None

    n_units = cache[f"{mouse}/{proto['train_sessions'][0]}"]["n_units"]
    cfg = Exp01V2Config(n_units=n_units, dropout=0.25 if demo else 0.3)
    model = Exp01V2BiEncoder(cfg).to(device)
    n_params = model.count_params()
    print(f"[{mouse}] params={n_params} groups_fit={len(groups_fit)} calib={len(groups_calib)}", flush=True)
    assert n_params < 800_000 or demo, f"param budget exceeded: {n_params}"

    fit_ids = np.asarray(sorted(fit_set), dtype=np.int64)
    glyph_to_fit_i = {int(g): i for i, g in enumerate(fit_ids)}
    crops_t = torch.from_numpy(crops01).to(device)
    crops_fit = crops_t[fit_ids]

    # SVD anchor from mean cubes
    xs, ys = [], []
    rng0 = np.random.default_rng(0)
    for g in groups_fit:
        members = g["members"]
        trials = gather_group_trials(cache, members, k=len(members), rng=rng0, bootstrap=False)
        xs.append(trials.mean(0).reshape(-1))
        ys.append(int(g["target"]))
    X = np.stack(xs).astype(np.float32)
    Xc = X - X.mean(0, keepdims=True)
    u, s, vt = np.linalg.svd(Xc, full_matrices=False)
    d = min(cfg.d_trial, vt.shape[0] - 1)
    Wp = vt[:d].T.astype(np.float32)
    Z = Xc @ Wp
    # map Z to model space roughly by storing linear from mean-embedding — use Z directly as anchor input dim mismatch
    # Instead: set stroke SVD in z-space by encoding a subset once with untrained brain then LS — skip if fails
    with torch.no_grad():
        subset = groups_fit[:: max(1, len(groups_fit) // 512)][:512]
        z_list = []
        ys_s = []
        for g in subset:
            tr = gather_group_trials(cache, g["members"], k=3, rng=rng0, bootstrap=False)
            k = tr.shape[0]
            pad = np.zeros((3, tr.shape[1], 50), np.float32)
            mask = np.zeros(3, np.float32)
            pad[:k] = tr
            mask[:k] = 1
            z_list.append(
                encode_masked(
                    model,
                    torch.from_numpy(pad)[None].to(device),
                    torch.from_numpy(mask)[None].to(device),
                )
                .cpu()
                .numpy()[0]
            )
            ys_s.append(int(g["target"]))
        Zenc = np.stack(z_list).astype(np.float32)
        fit_svd_stroke(model, Zenc, np.asarray(ys_s, dtype=np.int64), crops01, device)

    ds = GroupDataset(groups_fit, cache, glyph_to_fit_i, seed=0)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_pad, drop_last=len(ds) > batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    contour = OrientedContourLoss().to(device)

    history = []
    best = {"score": -1.0, "epoch": 0}
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            trials = batch["trials"].to(device)
            mask = batch["mask"].to(device)
            fit_i = batch["fit_i"].to(device)
            trials = apply_train_augs(trials)
            z = encode_masked(model, trials, mask)
            # retrieval CE over fit gallery
            v = model.glyph(crops_fit)
            scale = model.log_scale.exp().clamp(1.0, 100.0)
            ret_logits = scale * (z @ v.t())
            ret_loss = F.cross_entropy(ret_logits, fit_i, label_smoothing=0.05)
            logits = model.stroke(z)
            tgt = crops_t[batch["glyph"].to(device)]
            stroke_loss = contour(logits, tgt)
            loss = ret_loss + stroke_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        tel = inner_calib_telemetry(model, cache, groups_calib, crops_t, fit_ids, device, max_n=96 if not demo else 32)
        # early-stop score: retrieval top1 + contour
        score = tel["ret_top1"] + tel["contour_iou"]
        rec = {"epoch": epoch, "loss": float(np.mean(losses)) if losses else None, "telemetry": tel, "score": score}
        history.append(rec)
        print(
            f"[{mouse}] ep {epoch}/{epochs} loss={rec['loss']:.4f} "
            f"calib_top1={tel['ret_top1']:.3f} iou={tel['contour_iou']:.3f}",
            flush=True,
        )
        if score >= best["score"]:
            best = {"score": score, "epoch": epoch, "telemetry": tel}
            torch.save(
                {"model": model.state_dict(), "cfg": cfg.__dict__, "mouse": mouse, "fit_ids": fit_ids, "epoch": epoch},
                out_dir / f"{mouse}_best.pt",
            )

    # reload best
    ckpt = torch.load(out_dir / f"{mouse}_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    post, post_sc = tune_post_on_calib(
        model, cache, groups_calib, bin_pics, device, fallback_groups=groups_fit
    )
    elapsed = time.perf_counter() - t0
    return {
        "mouse": mouse,
        "n_params": n_params,
        "best": best,
        "history": history,
        "post": post.__dict__,
        "post_calib_ocf": post_sc,
        "elapsed_sec": elapsed,
        "model": model,
        "post_params": post,
        "fit_ids": fit_ids,
    }


def main():
    ensure_volume_tmpdir()
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--skip-ensemble", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="Load *_best.pt and run Fold-0 OCF + ensemble only")
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    paths = load_paths(ROOT)
    cache_dir = paths.root / ".cache_tmp" / "exp01_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.official:
        root = resolve_official_root(cache_tmp=True, repo=ROOT)
        epochs = args.epochs or 35
        batch_size = args.batch_size or 128
        demo = False
        n_calib = 160
    else:
        root = paths.demo
        epochs = args.epochs or 3
        batch_size = args.batch_size or 8
        demo = True
        n_calib = 2

    device = pick_device()
    print(f"device={device} root={root} epochs={epochs} official={args.official}", flush=True)

    proto = build_fold_protocol(root, fold=args.fold, seed=0)
    bin_pics = binarize_glyphs(proto["pictures"])
    crops01 = crop_glyphs01(bin_pics)
    seen = proto["split"].seen_targets
    fit_glyphs, calib_glyphs = make_inner_calib(seen, n_calib=n_calib, seed=args.fold + 7)
    print(
        f"Fold{args.fold} held={proto['heldout_session']} fit_groups={len(proto['train_fit'])} "
        f"fit_glyphs={len(fit_glyphs)} calib_glyphs={len(calib_glyphs)} "
        f"S1={len(proto['val_s1'])} S2={len(proto['val_s2'])} S3={len(proto['val_s3'])}",
        flush=True,
    )

    cube_path = cache_dir / f"cubes_fold{args.fold}_{'official' if args.official else 'demo'}.npz"
    if cube_path.exists():
        print(f"loading cube cache {cube_path}", flush=True)
        cache = load_cube_cache(cube_path)
    else:
        print("building 5ms Anscombe session cube cache…", flush=True)
        cache = build_session_cube_cache(proto["blocks"])
        save_cube_cache(cache, cube_path)

    out_repo = paths.runs / "exp01_v2" / ("official" if args.official else "demo") / f"fold{args.fold}"
    out_repo.mkdir(parents=True, exist_ok=True)
    out_tmp = cache_dir / ("official" if args.official else "demo") / f"fold{args.fold}"
    out_tmp.mkdir(parents=True, exist_ok=True)

    results = {
        "allow_kaggle_submit": False,
        "official": args.official,
        "fold": args.fold,
        "heldout_session": proto["heldout_session"],
        "device": str(device),
        "epochs": epochs,
        "n_fit_glyphs": int(len(fit_glyphs)),
        "n_calib_glyphs": int(len(calib_glyphs)),
        "fit_groups": int(len(proto["train_fit"])),
        "fit_singles": int(sum(len(it["members"]) for it in proto["train_fit"])),
        "mice": {},
        "pipelines": {},
    }

    mouse_models = {}
    for mouse in ("mice1", "mice2"):
        if not any(it["mouse"] == mouse for it in proto["train_fit"]):
            continue
        if args.eval_only:
            ckpt_path = out_tmp / f"{mouse}_best.pt"
            if not ckpt_path.exists():
                ckpt_path = out_repo / f"{mouse}_best.pt"
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg = Exp01V2Config(**ckpt["cfg"])
            model = Exp01V2BiEncoder(cfg).to(device)
            model.load_state_dict(ckpt["model"])
            model.eval()
            # restore post from prior metrics if present
            prior = out_repo / "metrics.json"
            post = PostParams("soft_ramp", lo=0.25, hi=0.65)
            post_sc = None
            if prior.exists():
                prev = json.loads(prior.read_text(encoding="utf-8"))
                if mouse in prev.get("mice", {}) and "post" in prev["mice"][mouse]:
                    post = PostParams(**prev["mice"][mouse]["post"])
                    post_sc = prev["mice"][mouse].get("post_calib_ocf")
            else:
                calib_g = [it for it in proto["train_fit"] if it["mouse"] == mouse and int(it["target"]) in set(map(int, calib_glyphs))]
                post, post_sc = tune_post_on_calib(model, cache, calib_g, bin_pics, device)
            rec = {
                "mouse": mouse,
                "n_params": model.count_params(),
                "best": {"epoch": ckpt.get("epoch"), "score": None},
                "history": [],
                "post": post.__dict__,
                "post_calib_ocf": post_sc,
                "elapsed_sec": None,
                "model": model,
                "post_params": post,
                "fit_ids": ckpt.get("fit_ids"),
            }
            mouse_models[mouse] = rec
            results["mice"][mouse] = {
                "n_params": rec["n_params"],
                "best": rec["best"],
                "post": rec["post"],
                "post_calib_ocf": rec["post_calib_ocf"],
                "elapsed_sec": None,
                "eval_only": True,
            }
            continue

        rec = train_one_mouse(
            mouse=mouse,
            proto=proto,
            cache=cache,
            bin_pics=bin_pics,
            crops01=crops01,
            fit_glyphs=fit_glyphs,
            calib_glyphs=calib_glyphs,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            out_dir=out_tmp,
            demo=demo,
        )
        if rec is None:
            continue
        mouse_models[mouse] = rec
        results["mice"][mouse] = {
            "n_params": rec["n_params"],
            "best": rec["best"],
            "post": rec["post"],
            "post_calib_ocf": rec["post_calib_ocf"],
            "elapsed_sec": rec["elapsed_sec"],
            "history": rec["history"],
        }
        src = out_tmp / f"{mouse}_best.pt"
        if src.exists():
            (out_repo / f"{mouse}_best.pt").write_bytes(src.read_bytes())

    # --- Final Fold-0 OCF: exp01_v2 standalone ---
    print("Final Fold-0 OCF pass (exp01_v2)…", flush=True)
    ocf_memo = {}
    per_mouse_scores = {}
    per_mouse_acc = {}
    for mouse, rec in mouse_models.items():
        sc, acc = evaluate_fold_ocf(
            rec["model"],
            cache,
            proto,
            bin_pics,
            torch.from_numpy(crops01).to(device),
            rec["post_params"],
            device,
            mouse=mouse,
            max_ocf={"S1": 128 if demo else 340, "S2": 64 if demo else 400, "S3": 64 if demo else 400},
            ocf_memo=ocf_memo,
        )
        per_mouse_scores[mouse] = sc
        per_mouse_acc[mouse] = acc
        print(f"  {mouse} {sc}", flush=True)

    def macro_from_mice(pms):
        s1 = float(np.mean([pms[m]["S1"] for m in pms]))
        s2 = float(np.mean([pms[m]["S2"] for m in pms]))
        s3 = float(np.mean([pms[m]["S3"] for m in pms]))
        return {"S1": s1, "S2": s2, "S3": s3, "equal_mean": equal_mean(s1, s2, s3), "mice_equal": {m: pms[m]["equal_mean"] for m in pms}}

    results["pipelines"]["exp01_v2"] = macro_from_mice(per_mouse_scores)
    results["accuracy_exp01_v2"] = per_mouse_acc
    results["per_mouse_ocf_exp01_v2"] = per_mouse_scores

    # --- exp00_v2 anchor from stored metrics ---
    v2_path = paths.runs / "exp00_v2" / "official_fold0" / "metrics.json"
    if v2_path.exists() and args.official:
        stored = json.loads(v2_path.read_text(encoding="utf-8"))
        results["pipelines"]["exp00_v2"] = stored["pipelines"]["primary_S1open_S2S3top1"]
        results["accuracy_exp00_v2"] = stored.get("accuracy")

    # --- Simple ensemble: blend retrieval logits with exp00 prototypes on S2/S3; S1 blend stroke/proto ---
    if args.official and not args.skip_ensemble and mouse_models:
        print("Calibrated ensemble (Inner-Calib weights)…", flush=True)
        exp00 = _import_exp00_helpers()
        # fit compact features for exp00 on FIT glyphs only (no calib peek for training; calib for w)
        feat_cache = {k: compact_v1_features(b, standardize_block=True) for k, b in proto["blocks"].items()}
        ens = {"mice": {}, "macro": {}}
        raw_s = {t: [] for t in ("S1", "S2", "S3")}
        for mouse, rec in mouse_models.items():
            rec["model"].eval()
            fit_m = [it for it in proto["train_fit"] if it["mouse"] == mouse and int(it["target"]) in set(map(int, fit_glyphs))]
            Xtr, ytr = exp00._stack_items(feat_cache, fit_m)
            st = exp00._fit_whitened_prototypes(Xtr, ytr, pca_dim=256)
            # tune w on calib S2-like groups
            calib_g = [it for it in proto["train_fit"] if it["mouse"] == mouse and int(it["target"]) in set(map(int, calib_glyphs))]
            best_w, best_sc = 0.5, -1.0
            for w in (0.3, 0.5, 0.7, 0.85):
                # proxy: retrieval top1 on calib with blended sim
                rng = np.random.default_rng(0)
                correct = 0
                n = 0
                with torch.no_grad():
                    v_all = rec["model"].glyph(torch.from_numpy(crops01).to(device))
                    scale = rec["model"].log_scale.exp().clamp(1, 100)
                for g in calib_g[:96]:
                    # exp01
                    tr = gather_group_trials(cache, g["members"], k=4, rng=rng, bootstrap=True)
                    k = tr.shape[0]
                    pad = np.zeros((4, tr.shape[1], 50), np.float32)
                    mask = np.zeros(4, np.float32)
                    pad[:k] = tr
                    mask[:k] = 1
                    z = encode_masked(rec["model"], torch.from_numpy(pad)[None].to(device), torch.from_numpy(mask)[None].to(device))
                    sim1 = (scale * (z @ v_all.t())).detach().cpu().numpy()[0]
                    # exp00
                    x = np.mean([feat_cache[m.block_key][m.sample_index] for m in g["members"]], 0)[None]
                    xe = exp00._embed(st, x)
                    sim0 = np.full(len(bin_pics), -1e9, np.float32)
                    sim0[st["classes"]] = (xe @ st["centroids_n"].T)[0]
                    # normalize
                    s0 = (sim0 - sim0.max()) 
                    s1 = sim1 - sim1.max()
                    blend = w * s1 + (1 - w) * s0
                    pred = int(blend.argmax())
                    correct += int(pred == int(g["target"]))
                    n += 1
                sc = correct / max(n, 1)
                if sc > best_sc:
                    best_w, best_sc = w, sc
            ens["mice"][mouse] = {"w": best_w, "calib_top1": best_sc}

            # evaluate ensemble OCF on val
            mouse_sc = {}
            rng = np.random.default_rng(0 if mouse == "mice1" else 1)
            with torch.no_grad():
                v_all = rec["model"].glyph(torch.from_numpy(crops01).to(device))
                scale = rec["model"].log_scale.exp().clamp(1, 100)
                for tname, items_all in (("S1", proto["val_s1"]), ("S2", proto["val_s2"]), ("S3", proto["val_s3"])):
                    items = [it for it in items_all if it["mouse"] == mouse]
                    n_ocf = min(340 if tname == "S1" else 400, len(items))
                    idx = rng.choice(len(items), size=n_ocf, replace=False) if len(items) > n_ocf else np.arange(len(items))
                    items_s = [items[i] for i in idx]
                    T = 20 if tname == "S1" else (4 if tname == "S2" else 1)
                    preds = []
                    gts = []
                    for it in items_s:
                        tr = gather_group_trials(cache, it["members"], k=T, rng=rng, bootstrap=True)
                        k = tr.shape[0]
                        pad = np.zeros((T, tr.shape[1], 50), np.float32)
                        mask = np.zeros(T, np.float32)
                        pad[:k] = tr[:k]
                        mask[:k] = 1
                        z = encode_masked(
                            rec["model"],
                            torch.from_numpy(pad)[None].to(device),
                            torch.from_numpy(mask)[None].to(device),
                        )
                        sim1 = (scale * (z @ v_all.t())).detach().cpu().numpy()[0]
                        x = np.mean([feat_cache[m.block_key][m.sample_index] for m in it["members"]], 0)[None]
                        xe = exp00._embed(st, x)
                        sim0 = np.full(len(bin_pics), -1e9, np.float32)
                        sim0[st["classes"]] = (xe @ st["centroids_n"].T)[0]
                        s0 = sim0 - np.max(sim0[np.isfinite(sim0)])
                        s1 = sim1 - sim1.max()
                        blend = best_w * s1 + (1 - best_w) * s0
                        if tname == "S1":
                            stroke = logits_to_full_u8(rec["model"].stroke(z), rec["post_params"])[0]
                            gid = int(blend.argmax())
                            pred = stroke if best_w < 0.6 else bin_pics[gid]
                        else:
                            pred = bin_pics[int(blend.argmax())]
                        preds.append(pred)
                        gts.append(bin_pics[int(it["target"])])
                    sc = float(eval_ocf_uint8(np.stack(preds), np.stack(gts), device="cpu", batch_size=32).mean())
                    mouse_sc[tname] = sc
                    raw_s[tname].append(sc)
            mouse_sc["equal_mean"] = equal_mean(mouse_sc["S1"], mouse_sc["S2"], mouse_sc["S3"])
            ens["mice"][mouse]["ocf"] = mouse_sc
            print(f"  ensemble {mouse} w={best_w:.2f} {mouse_sc}", flush=True)

        ens["macro"] = {
            "S1": float(np.mean(raw_s["S1"])),
            "S2": float(np.mean(raw_s["S2"])),
            "S3": float(np.mean(raw_s["S3"])),
            "equal_mean": equal_mean(float(np.mean(raw_s["S1"])), float(np.mean(raw_s["S2"])), float(np.mean(raw_s["S3"]))),
        }
        results["pipelines"]["ensemble_top1"] = ens["macro"]
        results["ensemble_detail"] = ens

    # Fold-1 only if Fold-0 clears 18.0
    em0 = results["pipelines"].get("ensemble_top1", results["pipelines"]["exp01_v2"]).get("equal_mean", 0)
    results["fold1_triggered"] = bool(em0 >= 18.0)
    if results["fold1_triggered"]:
        results["fold1_note"] = "Fold-0 cleared 18.0 — Fold-1 not auto-run in this pass; re-invoke with --fold 1"
    else:
        results["fold1_note"] = f"Fold-0 best pipeline EM={em0:.3f} < 18.0; skip Fold-1"

    metrics_path = out_repo / "metrics.json"
    # strip non-serializable
    clean = json.loads(json.dumps(results, default=str))
    metrics_path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    notes = out_repo / "NOTES.md"
    notes.write_text(
        "\n".join(
            [
                "# exp01_v2",
                "",
                f"- ALLOW_KAGGLE_SUBMIT: False",
                f"- fold: {args.fold} heldout: {proto['heldout_session']}",
                f"- fit_glyphs: {len(fit_glyphs)} calib: {len(calib_glyphs)}",
                f"- pipelines: {json.dumps(clean.get('pipelines', {}), indent=2)}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(clean.get("pipelines"), indent=2))
    print(f"wrote {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
