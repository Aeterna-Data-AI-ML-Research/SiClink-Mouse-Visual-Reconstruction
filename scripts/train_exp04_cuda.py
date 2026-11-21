#!/usr/bin/env python3
"""Train/eval exp04 STA-ResUNet on CUDA with crash-safe resume.

Caches RankGauss cubes, per-epoch train state, per-mouse eval, and fold metrics.
Re-running the same --fold skips completed work unless --force.

ALLOW_KAGGLE_SUBMIT=False in repo. Submit is Mac-side conditional elsewhere.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources" / "participant_package_en"))

from siclink.features import load_pictures  # noqa: E402
from siclink.metrics import equal_mean, paired_bootstrap_equal_mean  # noqa: E402
from siclink.models.exp04_spatial import (  # noqa: E402
    STAResUNet,
    compute_sta_maps,
    oriented_contour_soft_iou_loss,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.st_features import block_trial_cubes_5ms  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    embed_whitened,
    fit_whitened_centroids,
    multiscale_v2_features,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False


def ocf_cuda_uint8(pred_u8: np.ndarray, gt_u8: np.ndarray, batch_size: int = 64) -> np.ndarray:
    from src.ocf.score import score

    p = pred_u8.astype(np.float32) / 255.0
    g = (gt_u8 >= 128).astype(np.float32)
    return np.asarray(score(p, g, device="cuda", batch_size=batch_size), dtype=np.float32)


def pool_trials(cache, item):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def rates_from_cube(cube_ntu: np.ndarray) -> np.ndarray:
    return cube_ntu[:, 4:40, :].mean(1).astype(np.float32)


def _atomic_npz(path: Path, **arrays):
    """Write npz atomically. Keep a .npz suffix on the temp name so savez does not append another."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".writing.npz")
    if tmp.exists():
        tmp.unlink()
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def build_rg_cubes(proto, cache_path: Path, force: bool = False):
    """Per-block RankGauss 5ms cubes → (N, T, U), disk-cached."""
    keys = sorted(proto["blocks"].keys())
    if cache_path.exists() and not force:
        data = np.load(cache_path, allow_pickle=False)
        if set(data.files) == set(keys):
            cache = {k: data[k] for k in keys}
            print(f"RESUME cubes from {cache_path} ({len(cache)} blocks)", flush=True)
            return cache
        print(f"cube cache key mismatch; rebuilding {cache_path}", flush=True)

    cache = {}
    for key, block in proto["blocks"].items():
        cube_nut = block_trial_cubes_5ms(block)  # (N, U, T=50)
        cube_ntu = np.transpose(cube_nut, (0, 2, 1))  # (N, T, U)
        flat = cube_ntu.reshape(len(cube_ntu), -1)
        rg = rank_gauss_block(flat).reshape(cube_ntu.shape).astype(np.float32)
        cache[key] = rg
        print(f"  cube {key} {rg.shape}", flush=True)
    _atomic_npz(cache_path, **cache)
    print(f"saved cubes → {cache_path}", flush=True)
    return cache


def build_ms_cache(proto, mouse: str, cache_path: Path, force: bool = False):
    keys = sorted(k for k, b in proto["blocks"].items() if b.mouse == mouse)
    if cache_path.exists() and not force:
        data = np.load(cache_path, allow_pickle=False)
        if set(data.files) == set(keys):
            print(f"RESUME ms feats {mouse} from {cache_path}", flush=True)
            return {k: data[k] for k in keys}
    cache = {}
    for key in keys:
        block = proto["blocks"][key]
        cache[key] = rank_gauss_block(multiscale_v2_features(block)).astype(np.float32)
        print(f"  ms {key} {cache[key].shape}", flush=True)
    _atomic_npz(cache_path, **cache)
    return cache


def fold_metrics_complete(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        m = json.loads(path.read_text())
        em = m.get("exp04_spatial", {}).get("equal_mean")
        return em is not None and "mice1" in m.get("mice", {}) and "mice2" in m.get("mice", {})
    except Exception:
        return False


def mouse_eval_complete(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        m = json.loads(path.read_text())
        if all(t in m for t in ("S1", "S2", "S3", "equal_mean")) and "raw" in m:
            return m
    except Exception:
        return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--max-s2", type=int, default=2408)
    ap.add_argument("--max-s3", type=int, default=2408)
    ap.add_argument("--skip-package", action="store_true", default=True)
    ap.add_argument("--package", action="store_true")
    ap.add_argument("--force", action="store_true", help="Ignore caches / retrain from scratch")
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    if not args.demo and not args.official:
        ap.error("--demo or --official")

    t_all = time.perf_counter()
    paths = load_paths(ROOT)
    out = paths.runs / "exp04_cuda" / f"fold{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = paths.root / ".cache_tmp" / "exp04"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} resume={'off' if args.force else 'on'}", flush=True)

    metrics_path = out / "metrics.json"
    if fold_metrics_complete(metrics_path) and not args.force:
        m = json.loads(metrics_path.read_text())
        print(f"RESUME_SKIP fold{args.fold} already complete EM={m['exp04_spatial']['equal_mean']:.4f}", flush=True)
        print(json.dumps({"exp04_spatial": m["exp04_spatial"]}, indent=2))
        return

    root = paths.demo if args.demo else paths.official
    if not (root / "catalog.json").exists():
        root = Path("data/demo_dataset" if args.demo else "data/official_dataset")

    proto = build_fold_protocol(root, fold=args.fold, seed=0)
    bin_pics = binarize_glyphs(load_pictures(root))
    print(f"held={proto['heldout_session']} G={len(bin_pics)}", flush=True)

    cube_path = cache_dir / f"rg_cubes_fold{args.fold}.npz"
    cache = build_rg_cubes(proto, cube_path, force=args.force)
    results = {
        "allow_kaggle_submit": False,
        "fold": args.fold,
        "heldout": proto["heldout_session"],
        "mice": {},
        "raw": {},
    }

    for mouse in ("mice1", "mice2"):
        mouse_eval_path = out / f"{mouse}_eval.json"
        prior = None if args.force else mouse_eval_complete(mouse_eval_path)
        if prior is not None:
            print(f"RESUME_SKIP {mouse} eval EM={prior['equal_mean']:.4f}", flush=True)
            results["mice"][mouse] = {k: v for k, v in prior.items() if k != "raw"}
            results["raw"][mouse] = prior["raw"]
            continue

        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        Xs, ys = [], []
        for it in fit:
            for m in it["members"]:
                Xs.append(cache[m.block_key][m.sample_index])
                ys.append(int(it["target"]))
        X = np.stack(Xs).astype(np.float32)
        y = np.asarray(ys, dtype=np.int64)
        n_units = X.shape[-1]
        t_bins = X.shape[1]
        print(f"{mouse} fit {X.shape} units={n_units}", flush=True)

        train_state_path = out / f"{mouse}_train_state.pt"
        final_ckpt = out / f"{mouse}_sta_resunet.pt"
        start_ep = 1
        use_amp = device.type == "cuda"

        if train_state_path.exists() and not args.force:
            try:
                state = torch.load(train_state_path, map_location=device, weights_only=False)
            except TypeError:
                state = torch.load(train_state_path, map_location=device)
            if int(state.get("epochs_target", -1)) == args.epochs and int(state["n_units"]) == n_units:
                sta = state["sta"]
                model = STAResUNet(n_units=n_units, t_bins=t_bins, d_emb=32).to(device)
                model.set_sta(sta)
                model.load_state_dict(state["state_dict"])
                opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
                opt.load_state_dict(state["opt"])
                start_ep = int(state["epoch"]) + 1
                print(f"RESUME {mouse} train from epoch {start_ep}/{args.epochs}", flush=True)
            else:
                print(f"train state mismatch for {mouse}; retraining", flush=True)
                start_ep = 1
                state = None
        else:
            state = None

        if start_ep == 1 and state is None:
            sta = compute_sta_maps(rates_from_cube(X), y, bin_pics, grid=16)
            model = STAResUNet(n_units=n_units, t_bins=t_bins, d_emb=32).to(device)
            model.set_sta(sta)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)

        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        loader = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=True)

        if start_ep <= args.epochs:
            for ep in range(start_ep, args.epochs + 1):
                model.train()
                total = 0.0
                for xb, yb in loader:
                    xb = xb.to(device)
                    gt = torch.from_numpy(bin_pics[yb.numpy()].astype(np.float32) / 255.0)[:, None].to(device)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                        pred = model(xb)
                    loss = oriented_contour_soft_iou_loss(pred.float(), gt)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    total += float(loss.detach()) * len(xb)
                print(f"  {mouse} ep{ep} loss={total/len(ds):.4f}", flush=True)
                torch.save(
                    {
                        "epoch": ep,
                        "epochs_target": args.epochs,
                        "state_dict": model.state_dict(),
                        "opt": opt.state_dict(),
                        "n_units": n_units,
                        "t_bins": t_bins,
                        "sta": sta,
                    },
                    train_state_path,
                )
        else:
            print(f"RESUME {mouse} train already at {args.epochs} epochs", flush=True)

        torch.save(
            {"state_dict": model.state_dict(), "n_units": n_units, "t_bins": t_bins, "sta": sta},
            final_ckpt,
        )

        ms_path = cache_dir / f"ms_fold{args.fold}_{mouse}.npz"
        cache_ms = build_ms_cache(proto, mouse, ms_path, force=args.force)
        Xms, yms = [], []
        for it in fit:
            for m in it["members"]:
                Xms.append(cache_ms[m.block_key][m.sample_index])
                yms.append(int(it["target"]))
        st = fit_whitened_centroids(np.stack(Xms), np.asarray(yms), pca_dim=256)
        classes = st["classes"]

        mouse_scores = {}
        for tname, items_all, n_take in (
            ("S1", proto["val_s1"], 680),
            ("S2", proto["val_s2"], args.max_s2),
            ("S3", proto["val_s3"], args.max_s3),
        ):
            items = [it for it in items_all if it["mouse"] == mouse]
            if len(items) > n_take // 2:
                rng = np.random.default_rng(0 if mouse == "mice1" else 1)
                idx = rng.choice(len(items), n_take // 2, replace=False)
                items = [items[i] for i in idx]
            if not items:
                continue
            Xv = np.stack([pool_trials(cache, it) for it in items]).astype(np.float32)
            yv = np.array([int(it["target"]) for it in items], dtype=np.int64)
            model.eval()
            with torch.no_grad():
                preds = []
                for i in range(0, len(Xv), args.bs):
                    p = model(torch.from_numpy(Xv[i : i + args.bs]).to(device)).cpu().numpy()
                    preds.append((p[:, 0] * 255.0).clip(0, 255).astype(np.uint8))
                spatial = np.concatenate(preds, 0)

            if tname == "S1":
                sc = ocf_cuda_uint8(spatial, bin_pics[yv])
            else:
                Xms_v = np.stack([pool_trials(cache_ms, it) for it in items]).astype(np.float32)
                Zw = embed_whitened(st, Xms_v)
                logits = Zw @ st["centroids_n"].T
                logits = (logits - logits.mean(1, keepdims=True)) / (logits.std(1, keepdims=True) + 1e-6)
                top = np.argpartition(-logits, 16, axis=1)[:, :16]
                chosen = []
                for i in range(len(items)):
                    cands = classes[top[i]]
                    cand_imgs = bin_pics[cands]
                    sp = np.repeat(spatial[i][None], len(cands), 0)
                    ocf_c = ocf_cuda_uint8(sp, cand_imgs)
                    rank = (-logits[i, top[i]]).argsort().argsort()
                    score = ocf_c - 0.5 * rank.astype(np.float32)
                    chosen.append(int(cands[int(np.argmax(score))]))
                pred_ids = np.asarray(chosen, dtype=np.int64)
                sc = ocf_cuda_uint8(bin_pics[pred_ids], bin_pics[yv])
            mouse_scores[tname] = float(sc.mean())
            mouse_scores[f"{tname}_n"] = int(len(sc))
            mouse_scores[f"{tname}_raw"] = sc.tolist()
            # incremental task checkpoint
            (out / f"{mouse}_{tname}_partial.json").write_text(
                json.dumps({"ocf": mouse_scores[tname], "n": mouse_scores[f"{tname}_n"]}),
                encoding="utf-8",
            )
            print(f"  {mouse} {tname} OCF={mouse_scores[tname]:.2f} n={len(sc)}", flush=True)

        mouse_scores["equal_mean"] = equal_mean(mouse_scores["S1"], mouse_scores["S2"], mouse_scores["S3"])
        raw = {t: mouse_scores[f"{t}_raw"] for t in ("S1", "S2", "S3")}
        payload = {k: v for k, v in mouse_scores.items() if not k.endswith("_raw")}
        payload["raw"] = raw
        mouse_eval_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        results["mice"][mouse] = {k: v for k, v in payload.items() if k != "raw"}
        results["raw"][mouse] = raw
        print(f"saved {mouse_eval_path}", flush=True)

    raw = {t: results["raw"]["mice1"][t] + results["raw"]["mice2"][t] for t in ("S1", "S2", "S3")}
    agg = {t: float(np.mean(raw[t])) for t in ("S1", "S2", "S3")}
    agg["equal_mean"] = equal_mean(agg["S1"], agg["S2"], agg["S3"])
    agg["bootstrap"] = paired_bootstrap_equal_mean(raw["S1"], raw["S2"], raw["S3"])
    agg["n"] = {t: len(raw[t]) for t in ("S1", "S2", "S3")}
    results["exp04_spatial"] = agg
    results["gate_em_ge_26"] = bool(agg["equal_mean"] >= 26.0)
    results["gate_tasks_ge_20"] = bool(agg["S1"] >= 20 and agg["S2"] >= 20 and agg["S3"] >= 20)
    results["elapsed_sec"] = time.perf_counter() - t_all
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"exp04_spatial": agg, "gates": {k: results[k] for k in ("gate_em_ge_26", "gate_tasks_ge_20")}}, indent=2))
    print(f"TOTAL {results['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
