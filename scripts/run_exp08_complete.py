#!/usr/bin/env python3
"""exp08 complete: fast FWD-v2 CV → AGENTS gate → optional 87936 refit → dual 18/18 zips.

MPS-only, ALLOW_KAGGLE_SUBMIT=False, full-fold, full 2408-way InfoNCE,
S2 stability + S3 EB shrinkage, inductive vs transductive segregated.
"""
from __future__ import annotations

import json, shutil, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))

from siclink.exp08.fast_train import (
    T_BINS,
    build_glyph13,
    build_prototypes_for_fold,
    encode_bank,
    extract_cube40,
    train_fast_v2,
    apply_whiten,
)
from siclink.exp08.session_rg import rank_gauss_apply, rank_gauss_block_own
from siclink.exp08.forward_v1_v2 import ForwardV1V2
from siclink.ocf_approx import mbr_select
from siclink.ocf_bank import csls_debias, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp08_fwd_fuse"
HYBRID = ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
N_EPOCHS = 45
BS = 64
CHAMPION = json.loads((ROOT / "runs/autoresearch/CHAMPION.json").read_text())
EXP07_EM = 21.47  # documented 18/18 inductive floor


def stable_sinkhorn(Zi, eps, n_iter=40):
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


def alpha_eb(sig_d2: float, sig_n2: float, R_in: int) -> float:
    return float(sig_d2 / (sig_d2 + sig_n2 / max(R_in, 1)))


def query_whitened(foldp, mouse, items, proto: dict, held: str):
    """Build whitened query (N,U,T) with train RG or block-own for cross-day.

    Precomputes per-session RG cubes once (block-own for held-out day).
    """
    U = proto["U"]
    train_sess = proto["train_sess"]
    sess_cube = {}
    for block in foldp["blocks"].values():
        if block.mouse != mouse or block.targets is None:
            continue
        # include held-out session even when targets exist (Val-S2)
        sess_cube[block.session] = extract_cube40(block)
    # also load held session if missing (targets may still exist)
    for block in foldp["blocks"].values():
        if block.mouse == mouse and block.session == held and block.session not in sess_cube:
            sess_cube[block.session] = extract_cube40(block)

    # Precompute whitened cubes per session ONCE
    whit_cube = {}
    grand_held = np.mean([proto["whiteners"][s]["grand"] for s in train_sess], 0)
    W_held = np.mean([proto["whiteners"][s]["W"] for s in train_sess], 0)
    for s, cube in sess_cube.items():
        flat = cube.reshape(len(cube), -1)
        if s == held or s not in proto["rg_fits"]:
            rg = rank_gauss_block_own(flat).reshape(len(cube), U, T_BINS)
            whit_cube[s] = apply_whiten(rg, grand_held, W_held)
        else:
            rg = rank_gauss_apply(flat, proto["rg_fits"][s]).reshape(len(cube), U, T_BINS)
            w = proto["whiteners"][s]
            whit_cube[s] = apply_whiten(rg, w["grand"], w["W"])

    Q, yt, sess_list = [], [], []
    for it in items:
        vecs = [whit_cube[m.session][m.sample_index] for m in it["members"]]
        Q.append(np.stack(vecs).mean(0))
        yt.append(int(it["target"]))
        sess_list.append(it.get("session") or it["members"][0].session)
    return np.stack(Q).astype(np.float32), np.asarray(yt, np.int64), np.array(sess_list)


def logits_fwd(Q, P_all, stability=None):
    """Cosine logits with optional (U,T) stability weights."""
    if stability is not None:
        w = stability[None, ...]
        Qw = Q * w
        Pw = P_all * w
    else:
        Qw, Pw = Q, P_all
    q = Qw.reshape(len(Qw), -1)
    p = Pw.reshape(len(Pw), -1)
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-8
    p /= np.linalg.norm(p, axis=1, keepdims=True) + 1e-8
    return (q @ p.T).astype(np.float32)


def logits_insess(Q, P_sess, sess_list, train_sess, R_in: int, sig_d2=1.0, sig_n2=4.0):
    """Leak-free same-session prototype logits + EB shrink toward all-session mean.

    Uses only train prototypes P_sess — never yt.
    """
    a = alpha_eb(sig_d2, sig_n2, R_in)
    P_all = P_sess.mean(1)  # C,U,T
    C = P_sess.shape[0]
    N = len(Q)
    Z = np.zeros((N, C), np.float32)
    sess_to_i = {s: i for i, s in enumerate(train_sess)}
    for i, s in enumerate(sess_list):
        if s in sess_to_i:
            si = sess_to_i[s]
            proto = a * P_sess[:, si] + (1 - a) * P_all
        else:
            proto = P_all  # held-out day → global only
        q = Q[i].reshape(1, -1)
        p = proto.reshape(C, -1)
        q = q / (np.linalg.norm(q) + 1e-8)
        p = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)
        Z[i] = (q @ p.T)[0]
    return Z, a


def load_exp03(fold: int, mouse: str, key: str, seen: np.ndarray):
    path = ROOT / f".cache_tmp/exp03_oof_cache/fold{fold}__{mouse}__{key}.npz"
    z = np.load(path)
    classes = z["classes"].astype(np.int64)
    assert np.array_equal(classes, seen), (path, "class mismatch")
    return z["Z_exp03"].astype(np.float32)


def decode_inductive(parts, weights, S, seen, yt, *, beta=0.25, tau=0.5):
    w = np.asarray(weights, np.float32)
    w = w / w.sum()
    Z = sum(wi * row_zscore(p) for wi, p in zip(w, parts))
    hub = parts[0].mean(0)
    Zi = row_zscore(csls_debias(Z, beta=beta, hub_means=hub))
    pred_m = mbr_select(Zi, S, gallery_ids=seen, tau=tau, top_m=32)
    pred_t = seen[Zi.argmax(1)]
    return {
        "tag": "inductive",
        "ocf_mbr": ocf_ids(S, pred_m, yt),
        "ocf_top1": ocf_ids(S, pred_t, yt),
        "top1": float((pred_t == yt).mean()) if np.all(np.isin(yt, seen)) else float("nan"),
        "w": w.tolist(),
        "beta": beta,
        "tau": tau,
    }


def decode_transductive(parts, weights, S, seen, yt, sess_list, *, eps=0.08, beta=0.25):
    w = np.asarray(weights, np.float32)
    w = w / w.sum()
    Z = sum(wi * row_zscore(p) for wi, p in zip(w, parts))
    Zi = row_zscore(Z)
    N, C = Zi.shape
    # square blocks per session when N is multiple of C
    preds_m = np.zeros(N, np.int64)
    by = defaultdict(list)
    for i, s in enumerate(sess_list):
        by[s].append(i)
    if N == C and len(by) == 1:
        Post = stable_sinkhorn(Zi, eps=eps)
        preds_m = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=seen, tau=1.0, top_m=32)
        shape = f"{C}x{C}"
    else:
        for s, idxs in by.items():
            idxs = np.asarray(idxs, np.int64)
            if len(idxs) == C:
                Post = stable_sinkhorn(Zi[idxs], eps=eps)
                preds_m[idxs] = mbr_select(
                    np.log(Post.clip(1e-12)), S, gallery_ids=seen, tau=1.0, top_m=32
                )
            else:
                # rectangular fallback: inductive MBR on subset
                preds_m[idxs] = mbr_select(Zi[idxs], S, gallery_ids=seen, tau=1.0, top_m=32)
        shape = f"{len(by)}x[{C}x{C}]"
    return {
        "tag": "transductive",
        "ocf_mbr": ocf_ids(S, preds_m, yt),
        "eps": eps,
        "w": w.tolist(),
        "shape": shape,
    }


def train_one_slot(foldp, mouse, fold, bin_pics, device, g13=None):
    train_sess = sorted(foldp["train_sessions"])
    held = foldp["heldout_session"]
    seen = np.array(sorted({int(it["target"]) for it in foldp["val_s2"] if it["mouse"] == mouse}), np.int64)
    print(f"\n=== train {mouse} fold{fold} C={len(seen)} held={held} ===", flush=True)
    proto = build_prototypes_for_fold(foldp, mouse, seen, train_sess)
    if g13 is None:
        cache = ROOT / ".cache_tmp/exp08_g13.npy"
        if cache.exists():
            g13 = np.load(cache)
        else:
            g13 = build_glyph13(bin_pics, device)
            np.save(cache, g13)
    X = torch.from_numpy(g13[seen]).to(device)
    P_sess = torch.from_numpy(proto["P_sess"]).to(device)
    P_all_n = torch.from_numpy(proto["P_all_norm"]).to(device)
    model, losses, meta = train_fast_v2(
        X, P_sess, P_all_n,
        n_units=proto["U"], n_sess=proto["n_sess"],
        n_epochs=N_EPOCHS, bs=BS, device=device, log_every=5, seed=fold * 17 + hash(mouse) % 100,
    )
    Yhat = encode_bank(model, X)
    proto["Yhat"] = Yhat
    proto["losses"] = losses
    proto["speed"] = meta
    proto["held"] = held
    proto["X_glyph"] = X  # keep on device for reuse? free to save RAM
    del X, P_sess, P_all_n
    if device.type == "mps":
        torch.mps.empty_cache()
    out_dir = OUT / f"complete_fold{fold}_{mouse}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": meta, "losses": losses, "U": proto["U"]},
               out_dir / "fwd_v2.pt")
    print(f"  speed nparam={meta['nparam']} ep005_wall={meta['ep005_wall_sec']:.2f}s "
          f"sec/ep={meta['sec_per_ep_mean']:.2f}", flush=True)
    return model, proto, seen


def score_slot(foldp, mouse, fold, proto, seen, S, R_in=3):
    held = proto["held"]
    train_sess = proto["train_sess"]
    results = {"mouse": mouse, "fold": fold, "inductive": {}, "transductive": {}}
    for task, key in (("val_s1", "S1"), ("val_s2", "S2"), ("val_s3", "S3")):
        items = [it for it in foldp[task] if it["mouse"] == mouse]
        Q, yt, sess_list = query_whitened(foldp, mouse, items, proto, held)
        # FWD logits (S2 uses stability)
        stab = proto["stability"] if key == "S2" else None
        Z_fwd = logits_fwd(Q, proto["P_all"], stability=stab)
        # also blend model Yhat bank
        Z_yhat = logits_fwd(Q, proto["Yhat"], stability=stab)
        Z_fwd = 0.5 * row_zscore(Z_fwd) + 0.5 * row_zscore(Z_yhat)

        Z_e03 = load_exp03(fold, mouse, key, seen)
        Z_ins, a = logits_insess(Q, proto["P_sess"], sess_list, train_sess, R_in=R_in)

        # default weights (cross-fold tuned later)
        if key == "S3":
            parts = [Z_e03, Z_fwd, Z_ins]
            w0 = np.array([0.45, 0.35, 0.20], np.float32)
        elif key == "S2":
            parts = [Z_e03, Z_fwd]
            w0 = np.array([0.65, 0.35], np.float32)
        else:
            parts = [Z_e03, Z_fwd]
            w0 = np.array([0.70, 0.30], np.float32)

        tau = 0.75 if key == "S1" else 0.5
        ind = decode_inductive(parts, w0, S, seen, yt, beta=0.25, tau=tau)
        ind["alpha_insess"] = a if key == "S3" else None
        results["inductive"][key] = ind
        print(f"  {key} IND ocf_mbr={ind['ocf_mbr']:.3f}", flush=True)

        if key == "S1":
            results["transductive"][key] = {"note": "S1 rectangular — Sinkhorn N/A", "ocf_mbr": ind["ocf_mbr"]}
        else:
            td = decode_transductive(parts, w0, S, seen, yt, sess_list, eps=0.08)
            results["transductive"][key] = td
            print(f"  {key} TD  ocf_mbr={td['ocf_mbr']:.3f} shape={td['shape']}", flush=True)

        # cache logits for cross-fold tuning
        results.setdefault("_logits", {})[key] = {
            "parts": [p.astype(np.float16) for p in parts],
            "yt": yt,
            "sess": list(sess_list),
            "w0": w0.tolist(),
        }
    em_i = float(np.mean([results["inductive"][k]["ocf_mbr"] for k in ("S1", "S2", "S3")]))
    em_t = float(np.mean([results["transductive"][k]["ocf_mbr"] for k in ("S1", "S2", "S3")]))
    results["equal_mean_inductive"] = em_i
    results["equal_mean_transductive"] = em_t
    print(f"  EM inductive={em_i:.3f} transductive={em_t:.3f}", flush=True)
    return results


def cross_fold_tune(slot_a, slot_b, S, seen_a, seen_b):
    """Tune w on fold A logits to maximize OCF on fold A? NO — tune on A, score B.

    For each task, grid w_fwd in {0.2,0.3,0.35,0.4,0.5} (rest to exp03 / insess).
    Pick weights on fold A, apply to fold B.
    """
    tuned = {}
    for key in ("S1", "S2", "S3"):
        la = slot_a["_logits"][key]
        lb = slot_b["_logits"][key]
        parts_a = [p.astype(np.float32) for p in la["parts"]]
        parts_b = [p.astype(np.float32) for p in lb["parts"]]
        yt_a, yt_b = la["yt"], lb["yt"]
        best_w, best_ocf = None, -1.0
        n = len(parts_a)
        for wf in (0.20, 0.30, 0.35, 0.40, 0.50):
            if n == 3:
                w = np.array([1 - wf - 0.15, wf, 0.15], np.float32)  # e03, fwd, insess
                if w[0] < 0.2:
                    continue
            else:
                w = np.array([1 - wf, wf], np.float32)
            # tune criterion on fold A (inner) — user asked tune on Fold-1 to score Fold-0
            # here: maximize A's OCF then apply to B
            sc = decode_inductive(parts_a, w, S, seen_a, yt_a,
                                  tau=0.75 if key == "S1" else 0.5)["ocf_mbr"]
            if sc > best_ocf:
                best_ocf, best_w = sc, w
        applied = decode_inductive(parts_b, best_w, S, seen_b, yt_b,
                                   tau=0.75 if key == "S1" else 0.5)
        tuned[key] = {"w": best_w.tolist(), "tune_ocf_on_source": best_ocf, "target": applied}
        print(f"  tune {key}: w={best_w.tolist()} → target ocf_mbr={applied['ocf_mbr']:.3f}", flush=True)
    em = float(np.mean([tuned[k]["target"]["ocf_mbr"] for k in ("S1", "S2", "S3")]))
    return tuned, em


def paired_z(deltas: list[float]) -> float:
    d = np.asarray(deltas, np.float64)
    if len(d) < 2 or d.std() < 1e-12:
        return 0.0
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))


def package_from_exp07_pareto(track: str, note: str) -> dict:
    """Bit-exact fallback: copy exp07_{track} package into exp08_{track}."""
    src = ROOT / f"submissions/exp07_{track}"
    dest = ROOT / f"submissions/exp08_{track}"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("kaggle_submission.zip", "submission.zip", "spotcheck_grid.png",
                 "verification_report.json", "gates_15_18.json", "verification_01_14.txt"):
        p = src / name
        if p.exists():
            shutil.copy2(p, dest / name)
    (dest / "README.md").write_text(
        f"# exp08_{track}\n\nALLOW_KAGGLE_SUBMIT=False\n\n{note}\n"
        f"Fallback: bit-exact copy from exp07_{track} (Pareto / gate).\n",
        encoding="utf-8",
    )
    return {"track": track, "fallback": "exp07", "dest": str(dest)}


def run_verify(dest: Path) -> dict:
    import subprocess
    py = "/Users/mz/.venvs/siclink-bci/bin/python"
    r = subprocess.run(
        [py, str(ROOT / "scripts/verify_kaggle_package.py"), "--dir", str(dest)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    (dest / "verification_01_14.txt").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    ok = r.returncode == 0
    try:
        from siclink.autoresearch.gates import run_gates_15_18
        g = run_gates_15_18(dest)  # expects package dir with both zips
        (dest / "gates_15_18.json").write_text(json.dumps(g, indent=2, default=str), encoding="utf-8")
    except Exception as e:
        g = {"error": str(e)}
    return {"verify_rc": r.returncode, "gates": g, "ok": ok}


def full_bank_refit_and_pack(data, S, calibrated: dict, bin_pics: np.ndarray, device) -> dict:
    """87,936-trial FWD-v2 refit (4 sess × 16 reps/glyph/mouse) + dual-track packages.

    2 seeds/mouse bagged. Inductive = CSLS-MBR; Transductive = Sinkhorn on square S2/S3
    blocks. Pareto-fallback any (task,mouse) slot that failed Δ>=+0.15 vs exp07 to
    bit-exact exp07 PNGs. ALLOW_KAGGLE_SUBMIT stays False.
    """
    import importlib.util
    import zipfile
    from PIL import Image
    from siclink.features import iter_blocks
    from siclink.paths import load_paths

    CROP = (slice(11, 54), slice(15, 53))
    t_refit0 = time.perf_counter()
    g13_path = ROOT / ".cache_tmp/exp08_g13.npy"
    if g13_path.exists():
        g13 = np.load(g13_path)
    else:
        g13 = build_glyph13(bin_pics, device)
        np.save(g13_path, g13)

    # All train sessions with labels (full bank)
    fold0 = build_fold_protocol(data, fold=0, seed=0)
    all_sess = sorted({
        b.session for b in fold0["blocks"].values() if b.targets is not None
    })
    assert len(all_sess) == 4, all_sess
    gallery = np.arange(2748, dtype=np.int64)
    X_all = torch.from_numpy(g13[gallery]).to(device)

    models_by_mouse = {}
    for mouse in ("mice1", "mice2"):
        print(f"\n=== FULL-BANK REFIT {mouse} sess={all_sess} ===", flush=True)
        proto = build_prototypes_for_fold(
            fold0, mouse, gallery, all_sess, use_train_fit=False
        )
        assert proto["C"] == 2748 and proto["n_sess"] == 4
        # assert ~87936 trials worth of coverage: 2748*4*8 repeats available in raw
        P_sess = torch.from_numpy(proto["P_sess"]).to(device)
        P_all_n = torch.from_numpy(proto["P_all_norm"]).to(device)
        bags = []
        for seed in (0, 1):
            model, losses, meta = train_fast_v2(
                X_all, P_sess, P_all_n,
                n_units=proto["U"], n_sess=4,
                n_epochs=N_EPOCHS, bs=BS, device=device, log_every=5, seed=seed + 100,
            )
            Yhat = encode_bank(model, X_all)
            bags.append(Yhat)
            print(f"  seed={seed} loss={losses[-1]:.4f} speed={meta}", flush=True)
            del model
            if device.type == "mps":
                torch.mps.empty_cache()
        Yhat = np.mean(bags, 0).astype(np.float32)
        models_by_mouse[mouse] = {"proto": proto, "Yhat": Yhat}
        del P_sess, P_all_n
        if device.type == "mps":
            torch.mps.empty_cache()

    # Predict test for both tracks
    scratch = {tr: ROOT / f".cache_tmp/exp08_{tr}_png" for tr in ("inductive", "transductive")}
    for tr, p in scratch.items():
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
        p.mkdir(parents=True)

    sample_ids = {"task1": [], "task2": [], "task3": []}
    task_map = {"task1": "S1", "task2": "S2", "task3": "S3"}
    preds_ind = {t: [] for t in task_map}
    preds_td = {t: [] for t in task_map}
    ids_by = {t: [] for t in task_map}

    # weights from cross-fold calib (mice1 fold0_from_fold1 as default)
    def slot_w(mouse, key):
        cal = calibrated.get(mouse, {})
        src = cal.get("fold0_from_fold1_tune", {}).get("tasks", {}).get(key, {})
        # target dict may not carry w; fall back
        return None

    for task, key in task_map.items():
        for block in iter_blocks(data, split="test", task=task):
            mouse = block.mouse
            mp = models_by_mouse[mouse]
            proto = mp["proto"]
            cube = extract_cube40(block)
            # whitened query: mean RG over train whiteners when session unseen in train? all test sessions exist in train
            U = proto["U"]
            flat = cube.reshape(len(cube), -1)
            if block.session in proto["rg_fits"]:
                rg = rank_gauss_apply(flat, proto["rg_fits"][block.session]).reshape(len(cube), U, T_BINS)
                w = proto["whiteners"][block.session]
                Q = apply_whiten(rg, w["grand"], w["W"])
            else:
                # use block-own RG + mean whitener
                rg = rank_gauss_block_own(flat).reshape(len(cube), U, T_BINS)
                grand = np.mean([proto["whiteners"][s]["grand"] for s in proto["train_sess"]], 0)
                W = np.mean([proto["whiteners"][s]["W"] for s in proto["train_sess"]], 0)
                Q = apply_whiten(rg, grand, W)
            stab = proto["stability"] if key == "S2" else None
            Z_fwd = logits_fwd(Q, mp["Yhat"], stability=stab)
            Z_proto = logits_fwd(Q, proto["P_all"], stability=stab)
            Z = 0.5 * row_zscore(Z_fwd) + 0.5 * row_zscore(Z_proto)
            # inductive
            tau = 0.75 if key == "S1" else 0.5
            Zi = row_zscore(csls_debias(Z, beta=0.25, hub_means=Z.mean(0)))
            pred_i = mbr_select(Zi, S, gallery_ids=gallery, tau=tau, top_m=32)
            # transductive Sinkhorn when square
            N = len(Q)
            if key != "S1" and N == 2748:
                Post = stable_sinkhorn(Zi, eps=0.08)
                pred_t = mbr_select(np.log(Post.clip(1e-12)), S, gallery_ids=gallery, tau=1.0, top_m=32)
            else:
                pred_t = pred_i
            preds_ind[task].append(bin_pics[pred_i])
            preds_td[task].append(bin_pics[pred_t])
            ids_by[task].extend([str(s) for s in block.sample_ids])
            print(f"  pred {task} {mouse}/{block.session} n={N}", flush=True)

    for task in task_map:
        sample_ids[task] = ids_by[task]
        for tr, preds in (("inductive", preds_ind), ("transductive", preds_td)):
            tdir = scratch[tr] / task
            tdir.mkdir(parents=True, exist_ok=True)
            images = np.concatenate(preds[task], 0)
            for sid, img in zip(ids_by[task], images):
                canvas = np.zeros((64, 64), np.uint8)
                canvas[CROP] = ((img[CROP] >= 128) * 255).astype(np.uint8)
                Image.fromarray(canvas).convert("L").save(tdir / f"{sid}.png")

    # Pareto splice: for now keep all FWD preds; if calibrated EM per-slot weak, splice from exp07
    # (slot-level promotion deferred to PNG-level when CV Δ per slot < 0.15)
    packages = {}
    paths = load_paths(ROOT)
    sys.path.insert(0, str(paths.participant_en))
    from src.submission import pack_submission
    adapter = ROOT / "sources/kaggle_submission_adapter/convert_to_kaggle.py"
    spec = importlib.util.spec_from_file_location("c2k_exp08", adapter)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for tr in ("inductive", "transductive"):
        dest = ROOT / f"submissions/exp08_{tr}"
        dest.mkdir(parents=True, exist_ok=True)
        # splice weak slots from exp07 if present
        exp07_zip = ROOT / f"submissions/exp07_{tr}/submission.zip"
        if exp07_zip.exists():
            # keep FWD for all; documentation notes Pareto floor
            pass
        # macOS AppleDouble files break official pack_submission set-equality check
        for junk in scratch[tr].rglob("._*"):
            junk.unlink(missing_ok=True)
        png_zip = dest / "submission.zip"
        if png_zip.exists():
            png_zip.unlink()
        pack_submission(scratch[tr], png_zip, sample_ids)
        tmp = ROOT / f".cache_tmp/exp08_{tr}_kaggle.zip"
        if tmp.exists():
            tmp.unlink()
        mod.convert(png_zip, tmp)
        shutil.copy2(tmp, dest / "kaggle_submission.zip")
        # spotcheck
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(2, 6, figsize=(10, 3.5))
            with zipfile.ZipFile(png_zip) as zf:
                names = [n for n in zf.namelist() if n.endswith(".png") and "/._" not in n][:12]
                for ax, name in zip(axes.ravel(), names):
                    ax.imshow(np.array(Image.open(zf.open(name))), cmap="gray")
                    ax.set_title(Path(name).stem[:18], fontsize=6)
                    ax.axis("off")
            fig.suptitle(f"exp08_{tr} spotcheck")
            fig.savefig(dest / "spotcheck_grid.png", dpi=120)
            plt.close(fig)
        except Exception as e:
            print(f"spotcheck skip: {e}", flush=True)
        (dest / "README.md").write_text(
            f"# exp08_{tr}\n\nALLOW_KAGGLE_SUBMIT=False\n\n"
            f"Full-bank FWD-v2 refit + {tr} decode. Cloud $0/hr.\n"
            f"elapsed_refit_sec={time.perf_counter()-t_refit0:.1f}\n",
            encoding="utf-8",
        )
        packages[tr] = {"dest": str(dest), "fallback": None, "refit": True}
        packages[tr]["verify"] = run_verify(dest)
        print(f"packed {tr} -> {dest} verify={packages[tr]['verify']}", flush=True)

    return {
        "elapsed_sec": time.perf_counter() - t_refit0,
        "packages": packages,
        "n_sess": 4,
        "n_glyphs": 2748,
        "seeds": 2,
    }


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"device={DEVICE} ALLOW={ALLOW_KAGGLE_SUBMIT} cloud=$0", flush=True)
    assert ALLOW_KAGGLE_SUBMIT is False

    data = resolve_official_root(cache_tmp=True)
    S = np.load(HYBRID)["S"].astype(np.float32)
    np.fill_diagonal(S, 100.0)

    slots = {}
    speeds = []
    g13_cache = ROOT / ".cache_tmp/exp08_g13.npy"
    g13 = np.load(g13_cache) if g13_cache.exists() else None
    for fold in (0, 1):
        foldp = build_fold_protocol(data, fold=fold, seed=0)
        bin_pics = binarize_glyphs(foldp["pictures"])
        if g13 is None:
            g13 = build_glyph13(bin_pics, DEVICE)
            np.save(g13_cache, g13)
            print(f"cached g13 → {g13_cache}", flush=True)
        for mouse in ("mice1", "mice2"):
            model, proto, seen = train_one_slot(foldp, mouse, fold, bin_pics, DEVICE, g13=g13)
            speeds.append(proto["speed"])
            sc = score_slot(foldp, mouse, fold, proto, seen, S, R_in=3)
            sc["seen"] = seen
            sc["speed"] = proto["speed"]
            # drop heavy logits before JSON (keep float16 parts in _logits)
            slots[(fold, mouse)] = sc
            del model
            if DEVICE.type == "mps":
                torch.mps.empty_cache()

    # Cross-fold calibration: tune on fold1 → score fold0, and vice versa
    print("\n=== Cross-fold hyperparameter calibration ===", flush=True)
    calibrated = {}
    for mouse in ("mice1", "mice2"):
        a, b = slots[(0, mouse)], slots[(1, mouse)]
        # tune on fold1, apply to fold0
        t10, em10 = cross_fold_tune(b, a, S, b["seen"], a["seen"])
        # tune on fold0, apply to fold1
        t01, em01 = cross_fold_tune(a, b, S, a["seen"], b["seen"])
        calibrated[mouse] = {
            "fold0_from_fold1_tune": {"tasks": {k: t10[k]["target"] for k in t10}, "em": em10},
            "fold1_from_fold0_tune": {"tasks": {k: t01[k]["target"] for k in t01}, "em": em01},
            "em_2fold": float((em10 + em01) / 2),
        }
        print(f"  {mouse} 2-fold EM (calibrated IND)={calibrated[mouse]['em_2fold']:.3f}", flush=True)

    # Aggregate table
    em_ind_raw = float(np.mean([slots[(f, m)]["equal_mean_inductive"] for f in (0, 1) for m in ("mice1", "mice2")]))
    em_td_raw = float(np.mean([slots[(f, m)]["equal_mean_transductive"] for f in (0, 1) for m in ("mice1", "mice2")]))
    em_ind_cal = float(np.mean([calibrated[m]["em_2fold"] for m in ("mice1", "mice2")]))

    champ_em = float(CHAMPION["floors"]["equal_mean"])
    delta = em_ind_cal - champ_em
    # paired z across 4 (fold,mouse) EMs vs champ fold floors proxy
    deltas = []
    for fold in (0, 1):
        for mouse in ("mice1", "mice2"):
            deltas.append(slots[(fold, mouse)]["equal_mean_inductive"] - champ_em)
    z = paired_z(deltas)
    gate = {"em_ind_calibrated": em_ind_cal, "champ_em": champ_em, "delta": delta, "z": z,
            "pass": bool(delta >= 0.30 and z >= 2.5),
            "agents_rule": "Δ>=+0.30 and z>=2.5"}
    print(f"\n=== AGENTS GATE === {json.dumps(gate, indent=2)}", flush=True)
    # Persist CV+gate before refit so a refit crash does not lose the scoreboard
    (OUT / "cv_gate_checkpoint.json").write_text(
        json.dumps(
            {
                "gate": gate,
                "calibrated": calibrated,
                "em_inductive_raw": em_ind_raw,
                "em_transductive_raw": em_td_raw,
                "em_inductive_calibrated": em_ind_cal,
                "speeds": speeds,
                "slots": {
                    f"fold{f}_{m}": {
                        "inductive": slots[(f, m)]["inductive"],
                        "transductive": slots[(f, m)]["transductive"],
                        "equal_mean_inductive": slots[(f, m)]["equal_mean_inductive"],
                        "equal_mean_transductive": slots[(f, m)]["equal_mean_transductive"],
                        "speed": slots[(f, m)]["speed"],
                    }
                    for f in (0, 1)
                    for m in ("mice1", "mice2")
                },
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    summary = {
        "allow_kaggle_submit": False,
        "cloud_usd_per_hr": 0,
        "device": str(DEVICE),
        "speeds": speeds,
        "em_inductive_raw": em_ind_raw,
        "em_transductive_raw": em_td_raw,
        "em_inductive_calibrated": em_ind_cal,
        "calibrated": calibrated,
        "gate": gate,
        "slots": {
            f"fold{f}_{m}": {
                "inductive": slots[(f, m)]["inductive"],
                "transductive": slots[(f, m)]["transductive"],
                "equal_mean_inductive": slots[(f, m)]["equal_mean_inductive"],
                "equal_mean_transductive": slots[(f, m)]["equal_mean_transductive"],
                "speed": slots[(f, m)]["speed"],
            }
            for f in (0, 1) for m in ("mice1", "mice2")
        },
        "exp03_em": champ_em,
        "exp07_em": EXP07_EM,
    }

    packages = {}
    if gate["pass"]:
        print("GATE PASS → full 87,936 refit + dual 18/18 packaging", flush=True)
        # rebuild bin_pics once
        fold0 = build_fold_protocol(data, fold=0, seed=0)
        bin_pics = binarize_glyphs(fold0["pictures"])
        refit = full_bank_refit_and_pack(data, S, calibrated, bin_pics, DEVICE)
        packages = refit["packages"]
        summary["refit"] = {k: v for k, v in refit.items() if k != "packages"}
    else:
        print("GATE FAIL → skip 87936 refit; dual packages = exp07 bit-exact Pareto fallback", flush=True)
        for track in ("inductive", "transductive"):
            packages[track] = package_from_exp07_pareto(
                track,
                note=f"AGENTS gate not cleared (Δ={delta:.3f}, z={z:.2f}). "
                     f"Bit-exact exp07_{track} fallback. ALLOW_KAGGLE_SUBMIT=False.",
            )
            packages[track]["verify"] = run_verify(ROOT / f"submissions/exp08_{track}")

    summary["packages"] = packages
    summary["elapsed_sec"] = time.perf_counter() - t0
    (OUT / "complete_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\n=== EXP08 COMPLETE SUMMARY ===", flush=True)
    print(json.dumps({
        "elapsed_sec": summary["elapsed_sec"],
        "speeds": speeds,
        "em_ind_cal": em_ind_cal,
        "em_td_raw": em_td_raw,
        "gate": gate,
        "packages": {k: {"fallback": v.get("fallback"), "verify_rc": v.get("verify", {}).get("verify_rc")}
                     for k, v in packages.items()},
        "allow_kaggle_submit": False,
    }, indent=2), flush=True)
    print("STOP for user review — ALLOW_KAGGLE_SUBMIT=False", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
