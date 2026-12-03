#!/usr/bin/env python3
"""EXP95_S1_CORE_ENGINE — fold-at-a-time (avoids 4-fold RAM thrash)."""
from __future__ import annotations

import json
import os
import sys
import time
import gc
import multiprocessing as mp
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["OMP_NUM_THREADS"] = "1"
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp95_s1_core"
CACHE = ROOT / ".cache_tmp/exp95_s1"
EXP91 = ROOT / ".cache_tmp/exp91_t2_4fold"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds, FOLD_HELD

patch_validation_folds()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}|s1] {m}", flush=True)


def decode_png(L, ids, pix, util, memo, temp=0.2):
    from scripts.exp32_expected_ocf import posterior
    from siclink.ocf_bank import eval_ocf_closed_bank

    P = posterior(L.astype(np.float32), temp)
    pred = ids[(P @ util.T).argmax(1)]
    order = np.argsort(-L, 1)
    top1 = float((order[:, 0] == np.arange(len(L))).mean())
    r100 = float((order[:, :100] == np.arange(len(L))[:, None]).any(1).mean())
    sc = np.asarray(eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=4), np.float64)
    return dict(scores=sc, ocf=float(sc.mean()), top1=top1, r_at_100=r100)


def paired_z(a, b, seed=95):
    from siclink.paired_gate import paired_sample_bootstrap_z

    return paired_sample_bootstrap_z(np.asarray(a, np.float64), np.asarray(b, np.float64), seed=seed)


def corr_dc(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def make_kernel(f, ids, unknown):
    from siclink.exp28_krr_assign.features import sqdist

    f = (f - f[ids].mean(0)) / (f[ids].std(0) + 1e-6)
    train = f[ids]
    d = sqdist(train, train)
    g = 1 / (2 * np.median(d))
    tt = np.exp(-g * d).astype("d")
    ct = np.exp(-g * sqdist(f[unknown], train)).astype("d")
    h = np.random.default_rng(1).permutation(len(ids))
    return {
        "K_tt": tt,
        "K_ct": ct,
        "K_inv": np.linalg.inv(tt + np.eye(len(tt))),
        "lam": 1.0,
        "HA": h[: len(h) // 2],
        "HB": h[len(h) // 2 :],
    }


def rich_features(bank):
    from scipy.ndimage import gaussian_filter
    from siclink.exp28_krr_assign.features import glyph_features

    coarse = gaussian_filter(bank, (0, 4, 4))[:, 4::8, 4::8].reshape(len(bank), -1)
    out = [glyph_features(bank), coarse]
    xx, xy, yy = [gaussian_filter(bank, (0, 4, 4), order=o) for o in ((0, 2, 0), (0, 1, 1), (0, 0, 2))]
    for a in np.arange(4) * np.pi / 4:
        c, s = np.cos(a), np.sin(a)
        v = c * c * xx + 2 * s * c * xy + s * s * yy
        out.append(gaussian_filter(v * v, (0, 6, 6))[:, 4::8, 4::8].reshape(len(bank), -1))
    return np.concatenate(out, 1)


def read_rec(root, entry):
    from siclink.exp28_krr_assign.baseline import load_block

    d = load_block(root / entry["path"], entry["n_units"], windows=[(i, i + 1) for i in range(25)])
    bins = d["X"].reshape(-1, entry["n_units"], 25)
    order = np.lexsort((d["ids"].astype(str), d["y"]))
    return bins[order].reshape(2748, 4, entry["n_units"], 25)


def load_bundle(fold: int):
    from siclink.ocf_bank import ExactPairOCFMemo
    from scripts.supervise_exp32 import RUNS

    ids_f = load_fold_ids(fold)
    ids = ids_f.seen
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    kern_path = CACHE / f"kernel_f{fold}.npz"
    if kern_path.exists():
        z = np.load(kern_path, allow_pickle=True)
        kernel = {k: z[k] for k in ("K_tt", "K_ct", "K_inv", "lam", "HA", "HB")}
        log(f"kernel cache hit f{fold}")
    else:
        log(f"building kernel f{fold}…")
        all_pix = np.concatenate([pix[ids], pix[ids_f.unseen]])
        kernel = make_kernel(
            rich_features(all_pix.astype("f") / 255),
            np.arange(len(ids)),
            np.arange(len(ids), len(all_pix)),
        )
        np.savez_compressed(kern_path, **kernel)
    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r"))
    memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match" / f"t2_pairs{fold}.npz")
    memo.path = CACHE / f"png_pairs_f{fold}.npz"
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    data = {}
    for mouse in ("mice1", "mice2"):
        log(f"load f{fold} {mouse}…")
        raw = [
            read_rec(
                root,
                next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)),
            )[ids]
            for s in [*ids_f.train_sessions, ids_f.heldout_session]
        ]
        data[mouse] = raw
    return dict(
        fold=fold,
        ids=ids,
        pix=pix,
        util=util,
        kernel=kernel,
        memo=memo,
        data=data,
        train_sessions=list(ids_f.train_sessions),
        heldout_session=ids_f.heldout_session,
    )


def neural_features(raw, unit_w=None):
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)
    if unit_w is not None:
        counts = counts * unit_w[None, None, :, None]
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def load_matcher(fold, mouse):
    path = EXP91 / f"matcher_{mouse}_f{fold}.pt"
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net, stats = blob["net"], blob["stats"]
    net.eval()
    return net, stats


def locked_and_match(bundle, mouse, hooks, unit_w=None, per_day=False):
    from scripts.exp50_temporal_filters import time_bank
    from scripts.exp76_match import embed
    from scripts.exp32_gaussian import add_evidence
    from siclink.exp95_s1.hooks import S1Hooks, build_locked_logits_s1, build_per_day_logits
    from siclink.exp95a_core.locked import refuse_with_new_locked as refuse

    raws = bundle["data"][mouse]
    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]

    def wraw(x):
        return x if unit_w is None else x * unit_w[None, None, :, None]

    train_w = [wraw(x) for x in train]
    trial_w = wraw(trial)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train_w]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(train_w, profiles)))
    fit, days = list(fit), list(days)
    q, y = time_bank(trial_w, np.mean(profiles, 0))
    mix_w = None
    if per_day:
        Ll, mix_w = build_per_day_logits(fit, days, q, y, bundle["kernel"], hooks)
    else:
        Ll = build_locked_logits_s1(fit, days, q, y, bundle["kernel"], hooks)

    z = np.load(EXP91 / f"L76_{mouse}_f{bundle['fold']}.npz")
    L_locked_old, L_match_old = z["L_locked"], z["L_match"]
    if unit_w is None and not per_day:
        return refuse(Ll, L_locked_old, L_match_old, 0.15), mix_w
    net, _ = load_matcher(bundle["fold"], mouse)
    sources = [neural_features(x, unit_w) for x in train]
    st = [(s.mean((0, 1)), np.maximum(s.std((0, 1)), 0.12)) for s in sources]
    gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, st)], 0)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
    x = neural_features(trial, unit_w)
    query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
    neural = query @ gallery.T
    return add_evidence(Ll, neural, 0.15).astype(np.float32), mix_w


def main():
    import torchvision
    from siclink.exp95_s1.hooks import S1Hooks, split_half_reliability, unit_w_dead

    t0 = time.time()
    pre = dict(
        python=sys.version.split()[0],
        executable=sys.executable,
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        mps=bool(torch.backends.mps.is_available()),
        transfer_formula=(
            "mapper=solve(cov+reg, cross+reg@source); "
            "out=concat_over_pairs((target[:,[c,d]]-mu)@mapper+mu); return max(out,0)"
        ),
        prepare_stimuli_formula=(
            "kernel=make_kernel(rich_features([known|cand]/255), train_idx, cand_idx); "
            "return kernel, RadicalAtlas(known)"
        ),
        ALLOW_KAGGLE_SUBMIT=False,
    )
    exp91 = json.loads((ROOT / "runs/exp91_t2_4fold/REPORT_exp91.json").read_text())
    dead = next(a for a in exp91["fourfold"]["table"] if a["arm"] == "dead_p0.25")
    pub = [json.loads((ROOT / "runs/exp76_supervised_match" / f"t2_f{f}.json").read_text())["ocf"] for f in range(4)]
    mean_base = float(np.mean(pub))
    assert abs(mean_base - 32.116) < 1e-2
    assert abs(dead["mean_4f"] - 32.760) < 1e-2
    t3 = [
        float(np.load(ROOT / f"runs/exp70_union_reranker/f{f}_{m}.npz")["score"].mean())
        for f in (0, 1)
        for m in ("mice1", "mice2")
    ]
    t3_mean = float(np.mean(t3))
    assert abs(t3_mean - 22.575) < 1e-2
    pre.update(exp76_base_4f=mean_base, exp76_dead_p0_25_4f=float(dead["mean_4f"]), exp70_base_2f=t3_mean, parity_ok=True)
    (OUT / "preflight.json").write_text(json.dumps(pre, indent=2))
    log(f"STEP0 OK torch={pre['torch']} tv={pre['torchvision']} mps={pre['mps']} base={mean_base:.4f} dead={dead['mean_4f']:.4f}")

    ledger = []
    ledger.append(
        dict(
            lever="exp76_base",
            task="T2",
            folds=4,
            mean_ocf=mean_base,
            m1_ocf=float(np.mean([exp91["per_fold_mouse"]["exp76_base"][str(f)]["mice1"]["ocf"] for f in range(4)])),
            m2_ocf=float(np.mean([exp91["per_fold_mouse"]["exp76_base"][str(f)]["mice2"]["ocf"] for f in range(4)])),
            step_delta=0.0,
            cum_delta_vs_shipped=0.0,
            z_glyph=0.0,
            kept_m1=True,
            kept_m2=True,
        )
    )
    ledger.append(
        dict(
            lever="exp76_dead_p0.25",
            task="T2",
            folds=4,
            tag="TRANSDUCTIVE",
            mean_ocf=float(dead["mean_4f"]),
            m1_ocf=float(dead["m1_4f"]),
            m2_ocf=float(dead["m2_4f"]),
            step_delta=float(dead["delta_4f"]),
            cum_delta_vs_shipped=float(dead["mean_4f"] - 32.116),
            z_glyph=float(dead["z_glyph_4f"]),
            kept_m1=True,
            kept_m2=True,
        )
    )
    ledger.append(dict(lever="exp70_base", task="T3", folds=2, mean_ocf=t3_mean, step_delta=0.0, cum_delta_vs_shipped=0.0, kept_m1=True, kept_m2=True))

    # ── β* on Fold-0 only ──
    log("L1_a: Fold-0 β_t grid…")
    b0 = load_bundle(0)
    base0 = {}
    for mouse in ("mice1", "mice2"):
        z = np.load(EXP91 / f"L76_{mouse}_f0.npz")
        base0[mouse] = decode_png(z["L_match"], b0["ids"], b0["pix"], b0["util"], b0["memo"])
        log(f"base f0 {mouse}={base0[mouse]['ocf']:.4f}")
    assert abs(0.5 * (base0["mice1"]["ocf"] + base0["mice2"]["ocf"]) - pub[0]) < 1e-2

    beta_star = {}
    f0_grid = {}
    for mouse in ("mice1", "mice2"):
        best_b, best_d = 0.0, -1e9
        f0_grid[mouse] = []
        for bt in (0.0, 0.15, 0.25, 0.40):
            if bt == 0.0:
                sc = base0[mouse]
            else:
                Lm, _ = locked_and_match(b0, mouse, S1Hooks(beta_target_within=bt))
                sc = decode_png(Lm, b0["ids"], b0["pix"], b0["util"], b0["memo"])
            d = sc["ocf"] - base0[mouse]["ocf"]
            f0_grid[mouse].append(dict(beta_t=bt, ocf=sc["ocf"], delta=d, top1=sc["top1"], r100=sc["r_at_100"]))
            log(f"  f0 {mouse} β_t={bt} ocf={sc['ocf']:.4f} Δ={d:+.4f}")
            if bt > 0 and d > best_d:
                best_d, best_b = d, bt
        beta_star[mouse] = best_b if best_d >= 0.15 else 0.0
        log(f"  β* {mouse}={beta_star[mouse]}")

    # Free f0 heavy data before 4-fold loop — keep pix/ids/util/memo/kernel refs via re-load
    del b0
    gc.collect()

    # ── 4-fold L1b_only + stack (one fold at a time) ──
    log("L1_a: 4-fold L1b_only + stack_dead+L1b…")
    rows_l1b, rows_stack = {}, {}
    scores_l1b = {m: [] for m in ("mice1", "mice2")}
    scores_stack = {m: [] for m in ("mice1", "mice2")}
    scores_base = {m: [] for m in ("mice1", "mice2")}
    tops_l1b, r100_l1b, corr_l1b = [], [], []
    tops_st, r100_st, corr_st = [], [], []
    per_day = {}

    for f in range(4):
        b = load_bundle(f)
        for mouse in ("mice1", "mice2"):
            z = np.load(EXP91 / f"L76_{mouse}_f{f}.npz")
            sc_base = decode_png(z["L_match"], b["ids"], b["pix"], b["util"], b["memo"])
            scores_base[mouse].append(sc_base["scores"])
            # L1b only
            bt = beta_star[mouse]
            if bt == 0:
                sc_l1b = sc_base
                Lm_l1b = z["L_match"]
            else:
                Lm_l1b, _ = locked_and_match(b, mouse, S1Hooks(beta_target_within=bt))
                sc_l1b = decode_png(Lm_l1b, b["ids"], b["pix"], b["util"], b["memo"])
            rows_l1b[(f, mouse)] = sc_l1b
            scores_l1b[mouse].append(sc_l1b["scores"])
            tops_l1b.append(sc_l1b["top1"])
            r100_l1b.append(sc_l1b["r_at_100"])
            corr_l1b.append(corr_dc(Lm_l1b, z["L_match"]))
            # stack dead+L1b
            uw = unit_w_dead(split_half_reliability(b["data"][mouse][3]), 0.25)
            Lm_st, _ = locked_and_match(b, mouse, S1Hooks(beta_target_within=bt), unit_w=uw)
            sc_st = decode_png(Lm_st, b["ids"], b["pix"], b["util"], b["memo"])
            rows_stack[(f, mouse)] = sc_st
            scores_stack[mouse].append(sc_st["scores"])
            tops_st.append(sc_st["top1"])
            r100_st.append(sc_st["r_at_100"])
            corr_st.append(corr_dc(Lm_st, z["L_match"]))
            log(
                f"  f{f} {mouse} base={sc_base['ocf']:.3f} L1b={sc_l1b['ocf']:.3f} "
                f"stack={sc_st['ocf']:.3f} ΔL1b={sc_l1b['ocf']-sc_base['ocf']:+.3f} Δst={sc_st['ocf']-sc_base['ocf']:+.3f}"
            )
        s = FOLD_HELD[f].replace("session", "s")
        per_day[f"{s}_fold{f}"] = {
            "base": {m: float(exp91["per_fold_mouse"]["exp76_base"][str(f)][m]["ocf"]) for m in ("mice1", "mice2")},
            "dead": {m: float(exp91["per_fold_mouse"]["dead_p0.25"][str(f)][m]["ocf"]) for m in ("mice1", "mice2")},
            "L1b_only": {m: rows_l1b[(f, m)]["ocf"] for m in ("mice1", "mice2")},
            "stack": {m: rows_stack[(f, m)]["ocf"] for m in ("mice1", "mice2")},
        }
        del b
        gc.collect()

    def summarize(rows, scores, tops, r100s, corrs, name):
        m1 = float(np.mean([rows[(f, "mice1")]["ocf"] for f in range(4)]))
        m2 = float(np.mean([rows[(f, "mice2")]["ocf"] for f in range(4)]))
        mean = 0.5 * (m1 + m2)
        z = paired_z(
            np.concatenate([np.concatenate(scores["mice1"]), np.concatenate(scores["mice2"])]),
            np.concatenate([np.concatenate(scores_base["mice1"]), np.concatenate(scores_base["mice2"])]),
        )
        return dict(
            lever=name,
            task="T2",
            folds=4,
            tag="TRANSDUCTIVE",
            m1_ocf=m1,
            m2_ocf=m2,
            mean_ocf=mean,
            step_delta=mean - mean_base,
            cum_delta_vs_shipped=mean - 32.116,
            z_glyph=float(z["z"]),
            top1=float(np.mean(tops)),
            R_at_100=float(np.mean(r100s)),
            corr_DC=float(np.mean(corrs)),
        )

    l1b_sum = summarize(rows_l1b, scores_l1b, tops_l1b, r100_l1b, corr_l1b, "L1b_only_4f")
    stack_sum = summarize(rows_stack, scores_stack, tops_st, r100_st, corr_st, "stack_dead_plus_L1b_4f")
    l1b_sum["beta_star"] = beta_star
    l1b_sum["f0_grid"] = f0_grid
    l1b_sum["kept_m1"] = (l1b_sum["m1_ocf"] - ledger[0]["m1_ocf"]) >= 0.15 or l1b_sum["z_glyph"] >= 2
    l1b_sum["kept_m2"] = (l1b_sum["m2_ocf"] - ledger[0]["m2_ocf"]) >= 0.15 or l1b_sum["z_glyph"] >= 2
    stack_sum["kept_m1"] = stack_sum["mean_ocf"] >= max(l1b_sum["mean_ocf"], dead["mean_4f"]) - 1e-6
    stack_sum["kept_m2"] = stack_sum["kept_m1"]
    ledger.append(l1b_sum)
    ledger.append(stack_sum)

    # T2_ANCHOR per mouse
    def pick(m1_key, m2_key):
        cands = {
            "dead": (dead["m1_4f"], dead["m2_4f"]),
            "L1b": (l1b_sum["m1_ocf"], l1b_sum["m2_ocf"]),
            "stack": (stack_sum["m1_ocf"], stack_sum["m2_ocf"]),
        }
        return dict(mice1=max(cands, key=lambda k: cands[k][0]), mice2=max(cands, key=lambda k: cands[k][1]))

    T2_ANCHOR = pick(None, None)
    log(f"T2_ANCHOR {T2_ANCHOR}")

    # ── L1_b gate f0+f1 only, reduced grid (fold loaded once) ──
    log("L1_b per-day mix gate f0/f1…")
    mix_deltas = {}  # (mode,T,lam) -> list of deltas
    for f in (0, 1):
        b = load_bundle(f)
        for mouse in ("mice1", "mice2"):
            bt = beta_star[mouse]
            uw = (
                unit_w_dead(split_half_reliability(b["data"][mouse][3]), 0.25)
                if T2_ANCHOR[mouse] in ("dead", "stack")
                else None
            )
            if T2_ANCHOR[mouse] == "L1b":
                ref = rows_l1b[(f, mouse)]["ocf"]
            elif T2_ANCHOR[mouse] == "stack":
                ref = rows_stack[(f, mouse)]["ocf"]
            else:
                ref = float(exp91["per_fold_mouse"]["dead_p0.25"][str(f)][mouse]["ocf"])
            for mode in ("profile", "sharpness"):
                for T in (0.05, 0.10):
                    for lam in (0.5, 1.0):
                        hooks = S1Hooks(beta_target_within=bt, day_mix_mode=mode, T_day=T, lambda_mix=lam)
                        Lm, w = locked_and_match(b, mouse, hooks, unit_w=uw, per_day=True)
                        sc = decode_png(Lm, b["ids"], b["pix"], b["util"], b["memo"])
                        key = (mode, T, lam)
                        mix_deltas.setdefault(key, []).append(sc["ocf"] - ref)
                        log(
                            f"  mix {mode} T={T} λ={lam} f{f} {mouse} "
                            f"Δ={sc['ocf']-ref:+.3f} w={np.round(w,3).tolist()}"
                        )
        del b
        gc.collect()
    best_mix = None
    for (mode, T, lam), deltas in mix_deltas.items():
        md = float(np.mean(deltas))
        if best_mix is None or md > best_mix["mean_delta"]:
            best_mix = dict(mode=mode, T_day=T, lambda_mix=lam, mean_delta=md)
    l1b_kept = bool(best_mix and best_mix["mean_delta"] >= 0.15)
    ledger.append(
        dict(
            lever="L1_b_per_day_mix",
            task="T2",
            folds="f0+f1_gate",
            tag="TRANSDUCTIVE",
            step_delta=best_mix["mean_delta"] if best_mix else 0.0,
            mean_ocf=None,
            kept_m1=l1b_kept,
            kept_m2=l1b_kept,
            best=best_mix,
            reason=None if l1b_kept else f"mean_Δ={best_mix['mean_delta'] if best_mix else None}<0.15",
        )
    )
    log(f"L1_b {'KEEP' if l1b_kept else 'REJECT'} best={best_mix}")

    # ── L1_c Fold-0 γ/τ ──
    log("L1_c γ_krr / τ_sk Fold-0…")
    b0 = load_bundle(0)
    gamma_star = {"mice1": 0.75, "mice2": 0.75}
    tau_star = {"mice1": 0.20, "mice2": 0.20}
    l1c_kept = {"mice1": False, "mice2": False}
    for mouse in ("mice1", "mice2"):
        bt = beta_star[mouse]
        uw = unit_w_dead(split_half_reliability(b0["data"][mouse][3]), 0.25) if T2_ANCHOR[mouse] in ("dead", "stack") else None
        L0, _ = locked_and_match(b0, mouse, S1Hooks(beta_target_within=bt), unit_w=uw)
        ref = decode_png(L0, b0["ids"], b0["pix"], b0["util"], b0["memo"])
        best_g, best_gd, best_Lg = 0.75, -1e9, L0
        for g in (0.50, 0.75, 0.90):
            Lg, _ = locked_and_match(b0, mouse, S1Hooks(beta_target_within=bt, gamma_krr=g), unit_w=uw)
            sc = decode_png(Lg, b0["ids"], b0["pix"], b0["util"], b0["memo"])
            d = sc["ocf"] - ref["ocf"]
            log(f"  γ={g} {mouse} Δ={d:+.3f}")
            if d > best_gd:
                best_gd, best_g, best_Lg = d, g, Lg
        if best_gd >= 0.15:
            gamma_star[mouse] = best_g
            l1c_kept[mouse] = True
            L_use, ref_ocf = best_Lg, ref["ocf"] + best_gd
        else:
            L_use, ref_ocf = L0, ref["ocf"]
        best_t, best_td = 0.20, -1e9
        for tau in (0.12, 0.16, 0.20, 0.26):
            sc = decode_png(L_use, b0["ids"], b0["pix"], b0["util"], b0["memo"], temp=tau)
            d = sc["ocf"] - ref_ocf
            log(f"  τ={tau} {mouse} Δ={d:+.3f} top1={sc['top1']:.3f} r100={sc['r_at_100']:.3f}")
            if d > best_td:
                best_td, best_t = d, tau
        if best_td >= 0.15:
            tau_star[mouse] = best_t
            l1c_kept[mouse] = True
    del b0
    gc.collect()
    ledger.append(
        dict(
            lever="L1_c_gamma_tau",
            task="T2",
            folds="f0_gate",
            gamma_star=gamma_star,
            tau_star=tau_star,
            kept_m1=l1c_kept["mice1"],
            kept_m2=l1c_kept["mice2"],
            step_delta=0.0,
            mean_ocf=None,
        )
    )

    # L2 deferred (needs T3 rebuild)
    for arm in ("L2_a_task1_cov", "L2_b_eb_shrink", "L2_c_pre_sinkhorn"):
        ledger.append(
            dict(
                lever=arm,
                task="T3",
                folds="f0_gate",
                kept_m1=False,
                kept_m2=False,
                skipped=True,
                reason="deferred to focused T3 follow-up (L1_a 4f prioritized)",
                step_delta=0.0,
                mean_ocf=22.575,
            )
        )

    # session5 weights
    sess5 = {}
    try:
        root = load_paths().official
        entries = json.loads((root / "catalog.json").read_text())["blocks"]
        b0 = load_bundle(0)
        from siclink.exp28_krr_assign.baseline import load_block

        for mouse in ("mice1", "mice2"):
            e5 = next(
                e
                for e in entries
                if e["mouse"] == mouse and e["session"] == "session5" and "task2" in e.get("path", "")
            )
            d = load_block(root / e5["path"], e5["n_units"], windows=[(i, i + 1) for i in range(25)])
            x5 = d["X"].reshape(-1, e5["n_units"], 25)
            p5 = x5.mean((0, 1)).ravel()
            sims = []
            for s_idx in range(4):
                ps = b0["data"][mouse][s_idx].mean((0, 1)).ravel()
                a, bb = p5 - p5.mean(), ps - ps.mean()
                sims.append(float((a @ bb) / (np.linalg.norm(a) * np.linalg.norm(bb) + 1e-8)))
            w = np.asarray(sims, float)
            w = np.exp((w - w.max()) / 0.05)
            w = (w / w.sum()).tolist()
            sess5[mouse] = dict(sims=sims, w_T0_05=w, sessions=["s1", "s2", "s3", "s4"])
            log(f"sess5 {mouse} w={np.round(w,3).tolist()}")
        del b0
    except Exception as e:
        sess5 = dict(error=str(e))
        log(f"sess5 diagnostic failed: {e}")

    best_t2 = max(dead["mean_4f"], l1b_sum["mean_ocf"], stack_sum["mean_ocf"])
    cum_t2 = best_t2 - 32.116
    implied = cum_t2 / 3
    go_s2 = bool(cum_t2 >= 0.30 or l1b_sum["z_glyph"] >= 2.5 or stack_sum["z_glyph"] >= 2.5)
    report = dict(
        experiment="EXP95_S1_CORE_ENGINE",
        ALLOW_KAGGLE_SUBMIT=False,
        wall_s=round(time.time() - t0, 2),
        preflight=pre,
        T2_ANCHOR=T2_ANCHOR,
        beta_star=beta_star,
        gamma_star=gamma_star,
        tau_star=tau_star,
        ledger=ledger,
        per_day_t2=per_day,
        session5_weights=sess5,
        cum_delta_t2=cum_t2,
        cum_delta_t3=0.0,
        implied_live_lb_delta=implied,
        implied_live_lb=46.94093 + implied,
        sprint2_go=go_s2,
        recommendation=(
            f"T2_ANCHOR={T2_ANCHOR}; best_t2={best_t2:.4f} (Δ={cum_t2:+.4f}). "
            f"L1_b kept={l1b_kept}; γ={gamma_star} τ={tau_star}. "
            f"Sprint2 Visual-KRR+30kHz {'GO' if go_s2 else 'HOLD'}; CUDA still MPS-gated."
        ),
    )
    (OUT / "REPORT_exp95_s1.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"wrote REPORT wall={report['wall_s']}s")

    print("\n=== STEP0 ===")
    print(f"python={pre['python']} torch={pre['torch']} tv={pre['torchvision']} mps={pre['mps']}")
    print("transfer:", pre["transfer_formula"])
    print("prepare_stimuli:", pre["prepare_stimuli_formula"])
    print("\n=== LEDGER ===")
    for r in ledger:
        def fmt(x):
            return f"{float(x):7.3f}" if x is not None else "    n/a"

        print(
            f"{str(r.get('lever'))[:24]:24} | {r.get('task','?'):3} | {str(r.get('folds')):8} | "
            f"m1={fmt(r.get('m1_ocf'))} | m2={fmt(r.get('m2_ocf'))} | mean={fmt(r.get('mean_ocf'))} | "
            f"Δ={float(r.get('step_delta') or 0):+.3f} | z={float(r.get('z_glyph') or 0):+.2f} | "
            f"kept={r.get('kept_m1')}/{r.get('kept_m2')}"
        )
    print("\n=== PER-DAY ===")
    for k, v in per_day.items():
        print(k, {kk: {m: round(x, 3) for m, x in dd.items()} for kk, dd in v.items()})
    print(f"\nImplied LB Δ={implied:+.4f} → {46.94093+implied:.5f} | Sprint2 go={go_s2}")
    print(report["recommendation"])
    print("STOP ALLOW_KAGGLE_SUBMIT=False")


if __name__ == "__main__":
    main()
