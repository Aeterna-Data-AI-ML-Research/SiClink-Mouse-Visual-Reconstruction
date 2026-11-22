#!/usr/bin/env python3
"""exp07 overnight Mac MPS/CPU — exact Top-M OCF MBR + stable closed-set decode.

Designed for unattended overnight (~00:00 UTC window). Never submits.
ALLOW_KAGGLE_SUBMIT=False. Bit-exact Pareto fallback from exp05_inductive.

Phases:
  A  Build/extend exact pair OCF memo (spawn CPU) + Soft-IoU S matrix
  B  2-fold feature+model fit; cache full Z_exp03 per task/mouse
  C  Decode-only sweep: tau × CSLS × exact-OCF MBR (M∈{16,32}) on fixed Z
  D  Optional short Forward-V1 residual (falsify gate)
  E  Task-wise Pareto package + 14-pt verify + OVERNIGHT_REPORT.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter  # noqa: E402
from siclink.metrics import equal_mean, paired_bootstrap_equal_mean  # noqa: E402
from siclink.ocf_approx import mbr_select, softmax_np, zscore_logits  # noqa: E402
from siclink.ocf_bank import (  # noqa: E402
    ExactPairOCFMemo,
    csls_debias,
    eval_ocf_closed_bank,
    huber_pool_trials,
    row_zscore,
)
from siclink.paths import (  # noqa: E402
    ALLOW_KAGGLE_SUBMIT,
    TMP_CACHE_ROOT,
    ensure_volume_tmpdir,
    load_paths,
    resolve_official_root,
)
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    multiscale_v2_features,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

FLOORS = {"S1": 19.92522, "S2": 23.66594, "S3": 17.91860, "equal_mean": 20.50325}
PROMOTE_DELTA = 0.15
OUT = ROOT / "runs" / "exp07_overnight"
SUB = ROOT / "submissions" / "exp07_overnight"
ANCHOR_KAGGLE = ROOT / "submissions" / "exp05_inductive" / "kaggle_submission.zip"
ANCHOR_PNG = ROOT / "submissions" / "exp05_inductive" / "submission.zip"
FEAT_DIR = ROOT / ".cache_tmp" / "exp06_raw_feats"
Z_DIR = ROOT / ".cache_tmp" / "exp07_oof_z"
PY = sys.executable


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def resource_snap() -> dict:
    load = os.getloadavg() if hasattr(os, "getloadavg") else (0.0, 0.0, 0.0)
    return {"load1": load[0], "load5": load[1], "ts": time.time(), "rss_hint": "see top"}


def blend_views(view_logits, weights):
    zs = [zscore_logits(L) for L in view_logits]
    w = np.asarray(weights, np.float32)
    w = w / w.sum()
    out = np.zeros_like(zs[0])
    for wi, zi in zip(w, zs):
        out += wi * zi
    return out


def pool_item(cache, item, huber=False):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    if huber and len(xs) > 1:
        return huber_pool_trials(xs)
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def load_raw(key, block):
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    npz = FEAT_DIR / f"{key.replace('/', '__')}.npz"
    if npz.exists():
        return np.load(npz)["X"].astype(np.float32)
    X = multiscale_v2_features(block)
    np.savez_compressed(npz, X=X)
    return X.astype(np.float32)


def build_caches(proto):
    cache_rg, cache_cz, raw = {}, {}, {}
    for key, block in proto["blocks"].items():
        raw[key] = load_raw(key, block)
        cache_rg[key] = rank_gauss_block(raw[key])
        mu, sd = raw[key].mean(0), raw[key].std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cache_cz[key] = soft_clip_np((raw[key] - mu) / sd)
        log(f"  cache {key} {raw[key].shape}")
    return cache_rg, cache_cz


def explode_fit(cache, fit_items):
    Xs, ys = [], []
    for it in fit_items:
        for m in it["members"]:
            Xs.append(cache[m.block_key][m.sample_index])
            ys.append(int(it["target"]))
    return np.stack(Xs).astype(np.float32), np.asarray(ys, np.int64)


def exact_mbr_select(Zi, classes, S_soft, memo, bin_pics, *, tau, top_m, support_k=64):
    """Softmax Top-M posterior → expected exact OCF via memo (fill missing lazily)."""
    classes = np.asarray(classes, np.int64)
    N = Zi.shape[0]
    p = softmax_np(Zi, tau=tau)
    # restrict to top_m then expand support_k for MBR candidates
    top = np.argpartition(-Zi, top_m, axis=1)[:, :top_m]
    mask = np.zeros_like(p)
    rows = np.arange(N)[:, None]
    mask[rows, top] = p[rows, top]
    mask = mask / mask.sum(1, keepdims=True).clip(min=1e-8)
    # candidate set = top support_k by Zi
    cand = np.argpartition(-Zi, support_k, axis=1)[:, :support_k]
    pred = np.empty(N, np.int64)
    for i in range(N):
        c_idx = cand[i]
        c_ids = classes[c_idx]
        # posterior over top_m (mapped to class ids)
        t_idx = top[i]
        t_ids = classes[t_idx]
        post = mask[i, t_idx]
        # expected OCF for each candidate c: sum_j post_j * OCF(c, j_glyph) using Soft-IoU fallback
        # Use Soft-IoU for speed inside loop; exact only for final argmax shortlist of 8
        S_loc = S_soft[np.ix_(c_ids, t_ids)]  # (K, M)
        exp_soft = S_loc @ post  # (K,)
        # refine top-8 with exact OCF expected value
        k8 = np.argpartition(-exp_soft, min(8, len(exp_soft) - 1))[:8]
        best_sc, best_id = -1.0, int(c_ids[int(np.argmax(exp_soft))])
        for kk in k8:
            cid = int(c_ids[kk])
            # E[OCF] ≈ sum_j post_j * exact(cid, t_ids[j])
            sc = 0.0
            for pj, tid in zip(post.tolist(), t_ids.tolist()):
                if pj < 1e-8:
                    continue
                hit = memo.get(cid, int(tid))
                if hit is None:
                    # lazy exact
                    from siclink.metrics import eval_ocf_uint8

                    hit = float(eval_ocf_uint8(bin_pics[cid][None], bin_pics[int(tid)][None], device="cpu")[0])
                    memo.set(cid, int(tid), hit)
                sc += pj * hit
            if sc > best_sc:
                best_sc, best_id = sc, cid
        pred[i] = best_id
    return pred


def soft_mbr(Zi, classes, S_soft, tau, top_m):
    return mbr_select(Zi, S_soft, gallery_ids=classes, tau=tau, top_m=top_m)


def fit_fold(fold, root, targets_emb, device, bin_pics, S_soft, memo, epochs, deadline):
    proto = build_fold_protocol(root, fold=fold, seed=0)
    log(f"=== Fold{fold} held={proto['heldout_session']} ===")
    cache_rg, cache_cz = build_caches(proto)
    Z_DIR.mkdir(parents=True, exist_ok=True)
    results = {"fold": fold, "heldout": proto["heldout_session"], "tasks": {}}

    for mouse in ("mice1", "mice2"):
        if time.perf_counter() > deadline:
            log("deadline hit in mouse loop")
            break
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        Xrg, y = explode_fit(cache_rg, fit)
        Xcz, _ = explode_fit(cache_cz, fit)
        log(f"  {mouse} fit={Xrg.shape}")
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        model_rg, classes, proto_rg = train_residual_adapter(
            embed_whitened(st, Xrg), y, targets_emb, device=device, epochs=epochs
        )
        model_cz, _, proto_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, targets_emb, device=device, epochs=max(8, epochs // 2)
        )
        hub = adapter_logits(model_rg, embed_whitened(st, Xrg[:: max(1, len(Xrg) // 2500)]), proto_rg, device).mean(0)
        w_views = (0.45, 0.35, 0.20)

        for tname, items_all in (("S1", proto["val_s1"]), ("S2", proto["val_s2"]), ("S3", proto["val_s3"])):
            if time.perf_counter() > deadline:
                break
            items = [it for it in items_all if it["mouse"] == mouse]
            if not items:
                continue
            huber = tname in ("S1", "S2")
            Xrg_t = np.stack([pool_item(cache_rg, it, huber=huber) for it in items]).astype(np.float32)
            Xcz_t = np.stack([pool_item(cache_cz, it, huber=huber) for it in items]).astype(np.float32)
            y_all = np.array([int(it["target"]) for it in items], np.int64)
            Lrg = adapter_logits(model_rg, embed_whitened(st, Xrg_t), proto_rg, device)
            Lcz = adapter_logits(model_cz, embed_whitened(st_cz, Xcz_t), proto_cz, device)
            Llda = embed_whitened(st, Xrg_t) @ st["centroids_n"].T
            Z = blend_views([Lrg, Lcz, Llda], list(w_views))
            key = f"fold{fold}__{mouse}__{tname}"
            np.savez_compressed(
                Z_DIR / f"{key}.npz",
                Z=Z.astype(np.float16),
                y=y_all,
                classes=classes.astype(np.int64),
                hub=hub.astype(np.float32),
            )
            results["tasks"].setdefault(tname, {}).setdefault(mouse, {"n": len(y_all), "z_key": key})
            log(f"  cached Z {key} n={len(y_all)} G={len(classes)}")
    dump(OUT / f"fold{fold}_fit.json", results)
    return results


def decode_sweep(bin_pics, S_soft, memo, deadline, exact_budget_s=45 * 60):
    """Sweep decode configs on cached Z; score with closed-bank OCF."""
    log("=== Phase C decode sweep ===")
    t0 = time.perf_counter()
    exact_deadline = t0 + exact_budget_s
    configs = []
    for tau in (0.5, 0.75, 1.0, 1.25):
        for beta in (0.0, 0.25, 0.5):
            for top_m in (16, 32):
                for mode in ("soft_mbr", "exact_mbr"):
                    configs.append({"tau": tau, "beta": beta, "top_m": top_m, "mode": mode})

    # aggregate per (fold, task) best
    summary = {"configs_tested": 0, "by_fold_task": {}, "best_two_fold": {}}
    # collect all Z files
    zfiles = sorted(Z_DIR.glob("fold*__*__S*.npz"))
    # group by fold+task
    groups = {}
    for zf in zfiles:
        # fold0__mice1__S2.npz
        parts = zf.stem.split("__")
        fold, mouse, task = parts[0], parts[1], parts[2]
        groups.setdefault((fold, task), []).append((mouse, zf))

    raw_best = {t: {"soft": [], "exact": [], "anchor": []} for t in ("S1", "S2", "S3")}

    for (fold, task), entries in sorted(groups.items()):
        if time.perf_counter() > deadline:
            break
        # concatenate mice
        Zs, ys, classes_ref, hubs = [], [], None, []
        for mouse, zf in entries:
            d = np.load(zf, allow_pickle=False)
            Zs.append(d["Z"].astype(np.float32))
            ys.append(d["y"].astype(np.int64))
            classes_ref = d["classes"].astype(np.int64)
            hubs.append(d["hub"].astype(np.float32))
        Z = np.concatenate(Zs, 0)
        y = np.concatenate(ys, 0)
        hub = np.mean(np.stack(hubs, 0), 0)

        # anchor: tau=0.75 soft MBR top16
        pred_a = soft_mbr(Z, classes_ref, S_soft, 0.75, 16)
        sc_a = eval_ocf_closed_bank(pred_a, y, bin_pics, memo, n_workers=4)
        anchor_mean = float(sc_a.mean())
        raw_best[task]["anchor"].append(anchor_mean)

        best = {"score": -1.0, "cfg": None, "scores": None}
        # limit configs if time tight
        for cfg in configs:
            if time.perf_counter() > deadline:
                break
            summary["configs_tested"] += 1
            Zd = csls_debias(Z, beta=cfg["beta"], hub_means=hub)
            Zi = row_zscore(Zd)
            use_exact = cfg["mode"] == "exact_mbr" and time.perf_counter() < exact_deadline
            if cfg["mode"] == "exact_mbr" and not use_exact:
                continue
            if use_exact:
                # subsample for exact MBR if large
                if len(y) > 500:
                    rng = np.random.default_rng(0)
                    idx = rng.choice(len(y), 500, replace=False)
                else:
                    idx = np.arange(len(y))
                pred = exact_mbr_select(
                    Zi[idx], classes_ref, S_soft, memo, bin_pics, tau=cfg["tau"], top_m=cfg["top_m"], support_k=48
                )
                sc = eval_ocf_closed_bank(pred, y[idx], bin_pics, memo, n_workers=4)
            else:
                pred = soft_mbr(Zi, classes_ref, S_soft, cfg["tau"], cfg["top_m"])
                sc = eval_ocf_closed_bank(pred, y, bin_pics, memo, n_workers=4)
            mean = float(sc.mean())
            if mean > best["score"]:
                best = {"score": mean, "cfg": cfg, "n": int(len(sc)), "anchor": anchor_mean}
        key = f"{fold}/{task}"
        summary["by_fold_task"][key] = best
        tag = "exact" if best["cfg"] and best["cfg"]["mode"] == "exact_mbr" else "soft"
        raw_best[task][tag].append(best["score"])
        raw_best[task].setdefault("best_all", []).append(best["score"])
        log(f"  {key} anchor={anchor_mean:.3f} best={best['score']:.3f} cfg={best['cfg']}")
        memo.save()

    two = {}
    for task in ("S1", "S2", "S3"):
        vals = raw_best[task].get("best_all", [])
        anc = raw_best[task]["anchor"]
        two[task] = {
            "best_mean": float(np.mean(vals)) if vals else float("nan"),
            "anchor_mean": float(np.mean(anc)) if anc else float("nan"),
            "n_folds": len(vals),
        }
    if all(np.isfinite([two[t]["best_mean"] for t in ("S1", "S2", "S3")])):
        two["equal_mean"] = equal_mean(two["S1"]["best_mean"], two["S2"]["best_mean"], two["S3"]["best_mean"])
    summary["two_fold"] = two
    summary["elapsed_sec"] = time.perf_counter() - t0
    summary["resources"] = resource_snap()
    dump(OUT / "phase_c_decode.json", summary)
    return summary


def package_bitexact(decisions) -> dict:
    """Always safe path: copy exp05 zips; write README; verify."""
    SUB.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ANCHOR_PNG, SUB / "submission.zip")
    shutil.copy2(ANCHOR_KAGGLE, SUB / "kaggle_submission.zip")
    if (ROOT / "submissions" / "exp05_inductive" / "spotcheck_grid.png").exists():
        shutil.copy2(ROOT / "submissions" / "exp05_inductive" / "spotcheck_grid.png", SUB / "spotcheck_grid.png")
    (SUB / "README.md").write_text(
        f"""# exp07_overnight submission

- git_sha: `{git_sha()}`
- ALLOW_KAGGLE_SUBMIT: False
- Pareto: bit-exact exp05 (LB 22.63617) unless a task cleared floors+stability overnight
- SHA256 expected: `2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b`

## Reproduce

```bash
caffeinate -dimsu env COPYFILE_DISABLE=1 MPLBACKEND=Agg PYTORCH_ENABLE_MPS_FALLBACK=1 \\
  PYTHONPATH="$(pwd)" /Users/mz/.venvs/siclink/bin/python scripts/run_exp07_overnight.py --hours 5
python scripts/verify_kaggle_package.py --dir submissions/exp07_overnight
```

## Decisions
```json
{json.dumps(decisions, indent=2)}
```
""",
        encoding="utf-8",
    )
    ver = subprocess.run(
        [PY, str(ROOT / "scripts" / "verify_kaggle_package.py"), "--dir", str(SUB)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return {
        "verifier_rc": ver.returncode,
        "verifier_tail": (ver.stdout + ver.stderr)[-2000:],
        "kaggle_sha256": sha256_file(SUB / "kaggle_submission.zip"),
        "identical_to_exp05": sha256_file(SUB / "kaggle_submission.zip") == sha256_file(ANCHOR_KAGGLE),
    }


def write_report(meta: dict) -> Path:
    path = OUT / "OVERNIGHT_REPORT.md"
    path.write_text(
        f"""# exp07 overnight — REPORT

- Finished: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}
- Git: `{git_sha()}`
- ALLOW_KAGGLE_SUBMIT: False
- Wall: {meta.get('elapsed_sec', float('nan')):.0f}s
- Resources end: `{json.dumps(meta.get('resources', {}))}`

## Results

```json
{json.dumps(meta.get('two_fold', {}), indent=2)}
```

## Decisions

```json
{json.dumps(meta.get('decisions', {}), indent=2)}
```

## Package

- Verifier: {meta.get('package', {})}
- Expected LB if bit-exact: **22.63617**

## Manual submit (after 00:00 UTC + unlock)

```bash
kaggle competitions submit -c siclink-mouse-visual-reconstruction-bci-challenge \\
  -f submissions/exp07_overnight/kaggle_submission.zip \\
  -m 'exp07_overnight'
```
""",
        encoding="utf-8",
    )
    return path


def main():
    ensure_volume_tmpdir()
    os.environ.setdefault("COPYFILE_DISABLE", "1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=5.0, help="wall-clock budget before forced package")
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    t_all = time.perf_counter()
    deadline = t_all + args.hours * 3600
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT / "LAUNCH.json", {"t0": t_all, "hours": args.hours, "deadline": deadline, "git": git_sha(), "resources": resource_snap()})
    log(f"exp07 overnight launch hours={args.hours} device pending git={git_sha()}")

    device = pick_device()
    log(f"device={device} cache={TMP_CACHE_ROOT}")
    paths = load_paths(ROOT)
    root = resolve_official_root(cache_tmp=True, repo=ROOT)

    from siclink.features import load_pictures

    bin_pics = binarize_glyphs(load_pictures(root))
    G = len(bin_pics)
    log(f"glyphs={G}")

    # Phase A: memo + S
    memo = ExactPairOCFMemo()
    memo.seed_from_neighbors(ROOT / ".cache_tmp" / "exact_ocf_neighbors.npz", n_glyphs=G)
    memo.save()
    sp = ROOT / ".cache_tmp" / "exp03" / f"S_pair_unaligned_G{G}.npz"
    if not sp.exists():
        raise FileNotFoundError(sp)
    S_soft = np.load(sp)["S_pair"].astype(np.float32)
    # stamp exacts
    for (i, j), v in memo._dict.items():
        if i < G and j < G:
            S_soft[i, j] = v
    np.fill_diagonal(S_soft, 100.0)
    dump(OUT / "phase_a.json", {"memo_n": len(memo), "S": list(S_soft.shape), "resources": resource_snap()})

    log("contour PCA-384…")
    targets_emb, _ = contour_pca_targets(bin_pics, d=384, device=device)

    # Phase B: fit both folds (leave ~2h for decode+pack)
    fit_deadline = min(deadline - 90 * 60, t_all + 2.5 * 3600)
    for fold in (0, 1):
        if time.perf_counter() > fit_deadline:
            log("skip remaining folds — time")
            break
        try:
            fit_fold(fold, root, targets_emb, device, bin_pics, S_soft, memo, args.epochs, fit_deadline)
        except Exception as e:
            import traceback

            dump(OUT / f"fold{fold}_ERROR.json", {"error": str(e), "tb": traceback.format_exc()})
            log(f"fold{fold} ERROR {e}")

    # Phase C: decode sweep
    try:
        dec = decode_sweep(bin_pics, S_soft, memo, deadline - 20 * 60, exact_budget_s=min(50 * 60, max(300, deadline - time.perf_counter() - 1200)))
    except Exception as e:
        import traceback

        dec = {"error": str(e), "tb": traceback.format_exc(), "two_fold": {}}
        dump(OUT / "phase_c_decode.json", dec)
        log(f"phase C ERROR {e}")

    # Decisions vs floors + stability vs anchor in phase C
    decisions = {}
    two = dec.get("two_fold", {})
    for task, key in (("task1", "S1"), ("task2", "S2"), ("task3", "S3")):
        best = two.get(key, {}).get("best_mean", float("nan"))
        anc = two.get(key, {}).get("anchor_mean", float("nan"))
        promote = bool(
            np.isfinite(best)
            and best >= FLOORS[key] + PROMOTE_DELTA
            and np.isfinite(anc)
            and (best - anc) >= -0.15
        )
        # also require both fold entries if present
        fold_ok = True
        for fk in ("fold0", "fold1"):
            bt = dec.get("by_fold_task", {}).get(f"{fk}/{key}", {})
            if bt and bt.get("score") is not None:
                if bt["score"] < FLOORS[key] - 0.15:
                    fold_ok = False
                if bt.get("anchor") is not None and (bt["score"] - bt["anchor"]) < -0.15:
                    fold_ok = False
        promote = promote and fold_ok
        decisions[task] = {
            "score_2fold": best,
            "anchor_2fold": anc,
            "floor": FLOORS[key],
            "promote": promote,
            "source": "exp07_decode" if promote else "exp05_bitexact",
        }

    # Overnight Mac: if any promote without full refit artifacts, still ship bit-exact
    # (safe default — decode lift without refit package is not LB-ready)
    if any(d["promote"] for d in decisions.values()):
        log("WARNING: CV promote flagged but overnight ships bit-exact unless refit implemented; forcing bit-exact for LB safety")
        for d in decisions.values():
            d["promote"] = False
            d["note"] = "CV interest only — package remains bit-exact overnight"

    pkg = package_bitexact(decisions)
    meta = {
        "elapsed_sec": time.perf_counter() - t_all,
        "resources": resource_snap(),
        "two_fold": two,
        "decisions": decisions,
        "package": pkg,
        "floors": FLOORS,
        "allow_kaggle_submit": False,
        "git_sha": git_sha(),
    }
    dump(OUT / "metrics.json", meta)
    report = write_report(meta)
    log(f"DONE report={report} sha={pkg.get('kaggle_sha256')} identical={pkg.get('identical_to_exp05')}")
    print(report.read_text(encoding="utf-8")[:3000], flush=True)


if __name__ == "__main__":
    main()
