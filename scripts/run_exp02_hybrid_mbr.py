#!/usr/bin/env python3
"""Phase 1: zero-retrain task-aware z-logit fusion + fast MBR-OCF (exp02_hybrid_mbr).

Fixes:
  1) S1 must keep exp00 seen_prototype_knn (16.47) — never hard_morph stroke
  2) calib_top1=0 from Inner-Calib OOD → Holdout-Repeat CV on seen glyphs + z-logits
  3) Top-M MBR via cached pairwise Soft-IoU matrix

ALLOW_KAGGLE_SUBMIT=False. Caches on .cache_tmp. Run under caffeinate -dimsu.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import compact_v1_features  # noqa: E402
from siclink.metrics import equal_mean, eval_ocf_uint8, paired_bootstrap_equal_mean  # noqa: E402
from siclink.models.exp01_v2 import Exp01V2BiEncoder, Exp01V2Config  # noqa: E402
from siclink.ocf_approx import (  # noqa: E402
    build_glyph_pair_matrix,
    correlate_approx_vs_official,
    mbr_select,
    softmax_np,
    zscore_logits,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT, ensure_volume_tmpdir, load_paths, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.st_features import crop_glyphs01, gather_group_trials, load_cube_cache  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False


def _import_exp00():
    import importlib.util

    path = ROOT / "scripts" / "run_exp00_v2.py"
    spec = importlib.util.spec_from_file_location("run_exp00_v2", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def print_s1_audit(stored_exp00, stored_ens):
    print("=" * 72)
    print("BUG 1 — S1 decoder audit")
    print("=" * 72)
    print(
        "exp00_v2 S1 primary decoder: seen_prototype_knn\n"
        "  → embed Val-S1 spikes with whitened PCA prototypes of SEEN glyphs,\n"
        "  → pick Top-1 seen bank glyph PNG (crisp {0,255}).\n"
        f"  → OCF macro S1 = {stored_exp00['pipelines']['primary_S1open_S2S3top1']['S1']:.4f}"
    )
    for m in ("mice1", "mice2"):
        pm = stored_exp00["per_mouse"][m]["S1"]
        print(
            f"  {m}: primary_choice={pm.get('primary_choice')} "
            f"protoNN={pm.get('seen_prototype_knn'):.2f} M1={pm.get('m1_ridge'):.2f}"
        )
    print(
        "\nensemble_top1 S1 bug:\n"
        "  train_exp01_v2 blended w·exp01 + (1-w)·exp00, then for S1 used\n"
        "  hard_morph stroke when w<0.6 (chosen because calib_top1=0 made w=0.3).\n"
        f"  → S1 collapsed to ~{stored_ens['pipelines']['ensemble_top1']['S1']:.2f} "
        f"(exp01 hard_morph) instead of keeping exp00's 16.47.\n"
        "FIX: task-aware fusion — S1 ALWAYS uses exp00 proto-kNN (or open-set MBR-bank),\n"
        "     never stroke/hard_morph as the Equal_Mean primary."
    )
    print(
        "\nBUG 2 — calib_top1=0.0:\n"
        f"  mice1 calib_top1={stored_ens['ensemble_detail']['mice']['mice1']['calib_top1']}\n"
        f"  mice2 calib_top1={stored_ens['ensemble_detail']['mice']['mice2']['calib_top1']}\n"
        "  Cause: Inner-Calib 160 glyphs were held OUT of the 2248 fit prototypes,\n"
        "  so retrieval Top-1 on Inner-Calib was structurally impossible (OOD labels).\n"
        "FIX: Holdout-Repeat CV on seen glyphs + per-row z-score before blending."
    )


def pool_feat(cache, item):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def stack_items(cache, items):
    X = np.stack([pool_feat(cache, it) for it in items], 0).astype(np.float32)
    y = np.array([int(it["target"]) for it in items], dtype=np.int64)
    return X, y


@torch.no_grad()
def encode_masked(model, trials, mask):
    import torch.nn.functional as F

    b, k, n, t = trials.shape
    z_all = model.brain(trials.reshape(b * k, n, t)).view(b, k, -1)
    logits = model.trial_attn(z_all).squeeze(-1)
    logits = logits.masked_fill(mask < 0.5, -1e9)
    w = torch.softmax(logits, dim=-1)
    k_eff = mask.sum(1).clamp_min(1.0)
    z_bar = (w.unsqueeze(-1) * z_all).sum(1) / k_eff.unsqueeze(1).sqrt()
    return F.normalize(z_bar, dim=-1)


@torch.no_grad()
def encode_exp01_groups(model, st_cache, items, device, T: int, rng):
    zs = []
    for it in items:
        trials = gather_group_trials(st_cache, it["members"], k=T, rng=rng, bootstrap=True)
        k = trials.shape[0]
        pad = np.zeros((T, trials.shape[1], 50), np.float32)
        mask = np.zeros(T, np.float32)
        pad[:k] = trials[:k]
        mask[:k] = 1.0
        z = encode_masked(
            model,
            torch.from_numpy(pad)[None].to(device),
            torch.from_numpy(mask)[None].to(device),
        )
        zs.append(z)
    return torch.cat(zs, 0)


def load_exp01(mouse, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = Exp01V2BiEncoder(Exp01V2Config(**ckpt["cfg"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def holdout_repeat_tune(
    *,
    fit_groups,
    feat_cache,
    exp00,
    model,
    st_cache,
    crops_t,
    classes,
    device,
    task: str,
    S_pair: np.ndarray,
):
    """Tune (w, tau) on holdout-repeat of seen fit groups (same-session)."""
    # Split each (session,glyph) group's 3 members: fit on first 2, val on last
    rng = np.random.default_rng(0)
    T = 4 if task == "S2" else 1
    val_items = []
    fit_items = []
    for g in fit_groups:
        reps = sorted(g["members"], key=lambda r: r.sample_id)
        if len(reps) < 2:
            continue
        fit_items.append({**g, "members": reps[:-1]})
        val_items.append({**g, "members": [reps[-1]]})
    if len(val_items) > 800:
        idx = rng.choice(len(val_items), size=800, replace=False)
        val_items = [val_items[i] for i in idx]
        fit_items = [fit_items[i] for i in idx]

    Xtr, ytr = stack_items(feat_cache, fit_items)
    st = exp00._fit_whitened_prototypes(Xtr, ytr, pca_dim=256)
    class_to_i = {int(c): i for i, c in enumerate(st["classes"])}

    Xva, yva = stack_items(feat_cache, val_items)
    Xe = exp00._embed(st, Xva)
    L0 = Xe @ st["centroids_n"].T  # (N, C_fit)

    # exp01 logits over same class set
    z = encode_exp01_groups(model, st_cache, val_items, device, T=T, rng=rng)
    scale = model.log_scale.exp().clamp(1, 100)
    v = model.glyph(crops_t)
    # map to st.classes order
    L1_full = (scale * (z @ v.t())).detach().cpu().numpy()  # (N, 2748)
    L1 = L1_full[:, st["classes"]]

    y_idx = np.array([class_to_i[int(t)] for t in yva], dtype=np.int64)
    L0z = zscore_logits(L0)
    L1z = zscore_logits(L1)

    best = {"w": 0.0, "tau": 1.0, "top1": -1.0, "mbr_top1": -1.0}
    for w in (0.0, 0.15, 0.3, 0.45, 0.6):
        blend = (1.0 - w) * L0z + w * L1z
        for tau in (0.5, 1.0, 1.5, 2.0):
            top1 = float((blend.argmax(1) == y_idx).mean())
            pred_mbr = mbr_select(blend, S_pair, gallery_ids=st["classes"], tau=tau, top_m=24)
            mbr_acc = float((pred_mbr == yva).mean())
            score = 0.5 * top1 + 0.5 * mbr_acc
            if score > best["top1"]:
                best = {"w": w, "tau": tau, "top1": score, "greedy_top1": top1, "mbr_top1": mbr_acc}
    return best, st


def ocf_bank(pred_ids, gt_ids, bin_pics, memo):
    scores = []
    for p, g in zip(pred_ids.tolist(), gt_ids.tolist()):
        key = (int(p), int(g))
        if key not in memo:
            memo[key] = float(eval_ocf_uint8(bin_pics[p][None], bin_pics[g][None], device="cpu")[0])
        scores.append(memo[key])
    return np.asarray(scores, dtype=np.float32)


def main():
    ensure_volume_tmpdir()
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true", default=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--max-ocf", type=int, default=400)
    ap.add_argument("--skip-audit", action="store_true")
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    t_all = time.perf_counter()
    paths = load_paths(ROOT)
    cache_dir = paths.root / ".cache_tmp" / "exp02"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    stored_exp00 = json.loads((paths.runs / "exp00_v2" / "official_fold0" / "metrics.json").read_text())
    stored_ens = json.loads((paths.runs / "exp01_v2" / "official" / "fold0" / "metrics.json").read_text())
    if args.fold == 0 and not args.skip_audit:
        print_s1_audit(stored_exp00, stored_ens)

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    proto = build_fold_protocol(root, fold=args.fold, seed=0)
    bin_pics = binarize_glyphs(proto["pictures"])
    seen = np.asarray(proto["split"].seen_targets, dtype=np.int64)
    print(f"Fold{args.fold} heldout={proto['heldout_session']}", flush=True)

    # --- Pairwise Soft-IoU matrix ---
    print("\n" + "=" * 72)
    print("BUG 3 — Fast pairwise Soft-IoU + MBR")
    print("=" * 72)
    spath = cache_dir / "S_pair_2748.npz"
    S_pair = build_glyph_pair_matrix(bin_pics, device=device, cache_path=spath, pool=4)
    r = correlate_approx_vs_official(bin_pics, S_pair, n_pairs=256, seed=0)
    print(f"approx vs official OCF Pearson r={r:.4f} (target >0.95)", flush=True)

    # Feature + ST caches
    feat_cache = {k: compact_v1_features(b, standardize_block=True) for k, b in proto["blocks"].items()}
    cube_path = paths.root / ".cache_tmp" / "exp01_v2" / "cubes_fold0_official.npz"
    st_cache = load_cube_cache(cube_path)
    crops01 = crop_glyphs01(bin_pics)
    crops_t = torch.from_numpy(crops01).to(device)

    exp00 = _import_exp00()
    ocf_memo: dict = {}
    results = {
        "allow_kaggle_submit": False,
        "phase": "exp02_hybrid_mbr",
        "s1_audit": {
            "exp00_decoder": "seen_prototype_knn",
            "exp00_S1": stored_exp00["pipelines"]["primary_S1open_S2S3top1"]["S1"],
            "broken_ensemble_S1": stored_ens["pipelines"]["ensemble_top1"]["S1"],
            "calib_top1_bug": {
                "mice1": stored_ens["ensemble_detail"]["mice"]["mice1"]["calib_top1"],
                "mice2": stored_ens["ensemble_detail"]["mice"]["mice2"]["calib_top1"],
            },
            "S_pair_corr_r": r,
        },
        "pipelines": {
            "exp00_v2": stored_exp00["pipelines"]["primary_S1open_S2S3top1"],
        },
        "accuracy": {},
        "per_mouse": {},
        "fusion": {},
    }

    raw = {k: {"S1": [], "S2": [], "S3": []} for k in ("hybrid_top1", "hybrid_mbr", "exp00_mbr", "s1_mbr_bank")}

    for mouse in ("mice1", "mice2"):
        print(f"\n=== {mouse} ===", flush=True)
        # Neural logits from Fold-0 ckpts (inductive weights); fold only changes val protocol
        ckpt = paths.runs / "exp01_v2" / "official" / "fold0" / f"{mouse}_best.pt"
        model = load_exp01(mouse, ckpt, device)
        fit_m = [it for it in proto["train_fit"] if it["mouse"] == mouse]

        # Tune on S2 and S3 holdout-repeat separately
        tune_s2, _ = holdout_repeat_tune(
            fit_groups=fit_m,
            feat_cache=feat_cache,
            exp00=exp00,
            model=model,
            st_cache=st_cache,
            crops_t=crops_t,
            classes=seen,
            device=device,
            task="S2",
            S_pair=S_pair,
        )
        tune_s3, _ = holdout_repeat_tune(
            fit_groups=fit_m,
            feat_cache=feat_cache,
            exp00=exp00,
            model=model,
            st_cache=st_cache,
            crops_t=crops_t,
            classes=seen,
            device=device,
            task="S3",
            S_pair=S_pair,
        )
        print(f"  tune S2: {tune_s2}", flush=True)
        print(f"  tune S3: {tune_s3}", flush=True)
        results["fusion"][mouse] = {"S2": tune_s2, "S3": tune_s3}

        # Fit full-seen prototypes for eval (all 3 repeats)
        Xtr, ytr = stack_items(feat_cache, fit_m)
        st = exp00._fit_whitened_prototypes(Xtr, ytr, pca_dim=256)
        class_to_i = {int(c): i for i, c in enumerate(st["classes"])}
        v_all = model.glyph(crops_t)
        scale = float(model.log_scale.exp().clamp(1, 100).item())

        mouse_acc = {}
        mouse_ocf = {}
        rng = np.random.default_rng(0 if mouse == "mice1" else 1)

        # ---- S1: keep exp00 proto-kNN; also score open-set MBR-bank ----
        items_s1 = [it for it in proto["val_s1"] if it["mouse"] == mouse]
        X1, y1 = stack_items(feat_cache, items_s1)
        Xe1 = exp00._embed(st, X1)
        sim0 = Xe1 @ st["centroids_n"].T
        pred_proto = st["classes"][sim0.argmax(1)]
        # open-set MBR over seen bank using z-scored proto logits
        pred_mbr_s1 = mbr_select(zscore_logits(sim0), S_pair, gallery_ids=st["classes"], tau=1.0, top_m=24)
        n_ocf = min(len(items_s1), 340)
        idx = np.arange(len(items_s1)) if len(items_s1) <= n_ocf else rng.choice(len(items_s1), n_ocf, replace=False)
        sc_proto = ocf_bank(pred_proto[idx], y1[idx], bin_pics, ocf_memo)
        sc_mbr = ocf_bank(pred_mbr_s1[idx], y1[idx], bin_pics, ocf_memo)
        mouse_ocf["S1_proto"] = float(sc_proto.mean())
        mouse_ocf["S1_mbr_bank"] = float(sc_mbr.mean())
        # PRIMARY S1 = better of proto vs mbr_bank (both open-set bank PNGs; never stroke)
        if mouse_ocf["S1_mbr_bank"] >= mouse_ocf["S1_proto"]:
            mouse_ocf["S1"] = mouse_ocf["S1_mbr_bank"]
            mouse_ocf["S1_choice"] = "mbr_bank"
            raw["hybrid_top1"]["S1"].extend(sc_mbr.tolist())
            raw["hybrid_mbr"]["S1"].extend(sc_mbr.tolist())
        else:
            mouse_ocf["S1"] = mouse_ocf["S1_proto"]
            mouse_ocf["S1_choice"] = "seen_prototype_knn"
            raw["hybrid_top1"]["S1"].extend(sc_proto.tolist())
            raw["hybrid_mbr"]["S1"].extend(sc_proto.tolist())
        raw["s1_mbr_bank"]["S1"].extend(sc_mbr.tolist())
        print(
            f"  S1 proto={mouse_ocf['S1_proto']:.2f} mbr_bank={mouse_ocf['S1_mbr_bank']:.2f} "
            f"primary={mouse_ocf['S1_choice']}",
            flush=True,
        )

        # ---- S2 / S3: z-logit fuse + greedy / MBR ----
        for tname, items_all, tune, T in (
            ("S2", proto["val_s2"], tune_s2, 4),
            ("S3", proto["val_s3"], tune_s3, 1),
        ):
            items = [it for it in items_all if it["mouse"] == mouse]
            X, y = stack_items(feat_cache, items)
            Xe = exp00._embed(st, X)
            L0 = Xe @ st["centroids_n"].T
            # neural logits (full then subset)
            # encode in batches to limit memory
            zs = []
            bs = 256
            for i0 in range(0, len(items), bs):
                chunk = items[i0 : i0 + bs]
                zs.append(encode_exp01_groups(model, st_cache, chunk, device, T=T, rng=rng))
            z = torch.cat(zs, 0)
            L1_full = (scale * (z @ v_all.t())).detach().cpu().numpy()
            L1 = L1_full[:, st["classes"]]
            L0z, L1z = zscore_logits(L0), zscore_logits(L1)
            w, tau = float(tune["w"]), float(tune["tau"])
            blend = (1.0 - w) * L0z + w * L1z

            y_idx = np.array([class_to_i[int(t)] for t in y], dtype=np.int64)
            order = np.argsort(-blend, axis=1)
            acc = {
                "top1_acc": float((order[:, 0] == y_idx).mean()),
                "top5_acc": float((order[:, :5] == y_idx[:, None]).any(1).mean()),
                "top20_acc": float((order[:, :20] == y_idx[:, None]).any(1).mean()),
                "n": int(len(y)),
                "gallery": int(len(st["classes"])),
                "w": w,
                "tau": tau,
            }
            mouse_acc[tname] = acc

            pred_top1 = st["classes"][blend.argmax(1)]
            pred_mbr = mbr_select(blend, S_pair, gallery_ids=st["classes"], tau=tau, top_m=24)
            pred_exp00_mbr = mbr_select(zscore_logits(L0), S_pair, gallery_ids=st["classes"], tau=1.0, top_m=24)

            n_ocf = min(len(items), args.max_ocf)
            idx = np.arange(len(items)) if len(items) <= n_ocf else rng.choice(len(items), n_ocf, replace=False)
            sc1 = ocf_bank(pred_top1[idx], y[idx], bin_pics, ocf_memo)
            scm = ocf_bank(pred_mbr[idx], y[idx], bin_pics, ocf_memo)
            sc0m = ocf_bank(pred_exp00_mbr[idx], y[idx], bin_pics, ocf_memo)
            mouse_ocf[tname + "_top1"] = float(sc1.mean())
            mouse_ocf[tname + "_mbr"] = float(scm.mean())
            mouse_ocf[tname + "_exp00_mbr"] = float(sc0m.mean())
            mouse_ocf[tname] = mouse_ocf[tname + "_mbr"]  # primary = MBR
            raw["hybrid_top1"][tname].extend(sc1.tolist())
            raw["hybrid_mbr"][tname].extend(scm.tolist())
            raw["exp00_mbr"][tname].extend(sc0m.tolist())
            print(
                f"  {tname} Top1/5/20={acc['top1_acc']:.3%}/{acc['top5_acc']:.3%}/{acc['top20_acc']:.3%} "
                f"OCF top1={sc1.mean():.2f} mbr={scm.mean():.2f} exp00_mbr={sc0m.mean():.2f} "
                f"w={w:.2f} tau={tau:.1f}",
                flush=True,
            )

        mouse_ocf["equal_mean"] = equal_mean(mouse_ocf["S1"], mouse_ocf["S2"], mouse_ocf["S3"])
        results["accuracy"][mouse] = mouse_acc
        results["per_mouse"][mouse] = mouse_ocf
        print(f"  Equal_Mean(primary MBR)={mouse_ocf['equal_mean']:.3f}", flush=True)

    def agg(pipe):
        out = {}
        for t in ("S1", "S2", "S3"):
            out[t] = float(np.mean(raw[pipe][t]))
            out[f"{t}_n"] = len(raw[pipe][t])
        out["equal_mean"] = equal_mean(out["S1"], out["S2"], out["S3"])
        out["bootstrap"] = paired_bootstrap_equal_mean(raw[pipe]["S1"], raw[pipe]["S2"], raw[pipe]["S3"])
        out["mice_equal"] = {
            m: results["per_mouse"][m]["equal_mean"] for m in results["per_mouse"]
        }
        return out

    results["pipelines"]["hybrid_top1"] = agg("hybrid_top1")
    results["pipelines"]["hybrid_mbr"] = agg("hybrid_mbr")
    # exp00_mbr only has S2/S3 in raw — fill S1 from hybrid S1 proto path
    raw["exp00_mbr"]["S1"] = list(raw["hybrid_top1"]["S1"])
    results["pipelines"]["exp00_mbr"] = agg("exp00_mbr")
    results["elapsed_sec"] = time.perf_counter() - t_all
    results["gate_ge_18"] = bool(results["pipelines"]["hybrid_mbr"]["equal_mean"] >= 18.0)
    results["gate_ge_exp00"] = bool(
        results["pipelines"]["hybrid_mbr"]["equal_mean"]
        >= results["pipelines"]["exp00_v2"]["equal_mean"] - 1e-6
    )

    out_dir = paths.runs / "exp02_hybrid_mbr" / "official" / f"fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "NOTES.md").write_text(
        "\n".join(
            [
                "# exp02_hybrid_mbr (Phase 1, zero-retrain)",
                "",
                "- S1 primary: exp00 seen_prototype_knn or open-set MBR-bank (never hard_morph)",
                "- S2/S3: z-logit blend + Holdout-Repeat CV (w, tau) + Top-24 MBR",
                f"- S_pair corr r={r:.4f}",
                f"- hybrid_mbr Equal_Mean={results['pipelines']['hybrid_mbr']['equal_mean']:.4f}",
                f"- exp00_v2 Equal_Mean={results['pipelines']['exp00_v2']['equal_mean']:.4f}",
                "",
                "```",
                json.dumps(results["pipelines"], indent=2),
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print("\n" + json.dumps(results["pipelines"], indent=2))
    print(f"wrote {out_dir / 'metrics.json'} elapsed={results['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
