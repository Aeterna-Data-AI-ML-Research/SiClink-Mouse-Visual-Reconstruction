#!/usr/bin/env python3
"""EXP95_S2_RETINOTOPIC_AND_T3 — fold-at-a-time, no deferred arms."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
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

OUT = ROOT / "runs/exp95_s2_retinotopic_t3"
CACHE = ROOT / ".cache_tmp/exp95_s2"
EXP91 = ROOT / ".cache_tmp/exp91_t2_4fold"
S1 = ROOT / "runs/exp95_s1_core"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds, FOLD_HELD

patch_validation_folds()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}|s2] {m}", flush=True)


def empty_mps():
    gc.collect()
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def decode_png(L, ids, pix, util, memo, temp=0.2):
    from scripts.exp32_expected_ocf import posterior
    from siclink.ocf_bank import eval_ocf_closed_bank

    P = posterior(L.astype(np.float32), temp)
    pred = ids[(P @ util.T).argmax(1)]
    order = np.argsort(-L, 1)
    top1 = float((order[:, 0] == np.arange(len(L))).mean())
    r100 = float((order[:, :100] == np.arange(len(L))[:, None]).any(1).mean())
    sc = np.asarray(eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=4), np.float64)
    return dict(scores=sc, ocf=float(sc.mean()), top1=top1, r_at_100=r100, pred=pred)


def corr_dc(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def paired_z(a, b, seed=952):
    from siclink.paired_gate import paired_sample_bootstrap_z

    return paired_sample_bootstrap_z(np.asarray(a, np.float64), np.asarray(b, np.float64), seed=seed)


def read_rec(root, entry):
    from siclink.exp28_krr_assign.baseline import load_block

    d = load_block(root / entry["path"], entry["n_units"], windows=[(i, i + 1) for i in range(25)])
    bins = d["X"].reshape(-1, entry["n_units"], 25)
    order = np.lexsort((d["ids"].astype(str), d["y"]))
    return bins[order].reshape(2748, 4, entry["n_units"], 25)


def make_kernel_from_cache_or_build(fold, ids, unseen, pix):
    from scripts.run_exp32_overnight import rich_features, make_kernel

    kern_path = CACHE / f"kernel_f{fold}.npz"
    # reuse S1 kernels if present
    s1k = ROOT / f".cache_tmp/exp95_s1/kernel_f{fold}.npz"
    if kern_path.exists():
        z = np.load(kern_path, allow_pickle=True)
        return {k: z[k] for k in ("K_tt", "K_ct", "K_inv", "lam") if k in z.files} | {
            k: z[k] for k in ("HA", "HB") if k in z.files
        }
    if s1k.exists():
        z = np.load(s1k, allow_pickle=True)
        k = {kk: z[kk] for kk in z.files}
        np.savez_compressed(kern_path, **k)
        return k
    all_pix = np.concatenate([pix[ids], pix[unseen]])
    k = make_kernel(rich_features(all_pix.astype("f") / 255), np.arange(len(ids)), np.arange(len(ids), len(all_pix)))
    np.savez_compressed(kern_path, **k)
    return k


def load_t2_bundle(fold: int):
    from siclink.ocf_bank import ExactPairOCFMemo
    from scripts.supervise_exp32 import RUNS

    ids_f = load_fold_ids(fold)
    ids = ids_f.seen
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype("B")
    kernel = make_kernel_from_cache_or_build(fold, ids, ids_f.unseen, pix)
    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r"))
    memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match" / f"t2_pairs{fold}.npz")
    memo.path = CACHE / f"png_pairs_t2_f{fold}.npz"
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    data = {}
    for mouse in ("mice1", "mice2"):
        log(f"load T2 f{fold} {mouse}…")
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
        unseen=ids_f.unseen,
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
    net = blob["net"]
    net.eval()
    return net


def stack_logits(bundle, mouse, hooks, unit_w=None):
    """Rebuild S1 stack (dead+L1b) locked+matcher path."""
    from scripts.exp50_temporal_filters import time_bank
    from scripts.exp76_match import embed
    from scripts.exp32_gaussian import add_evidence
    from siclink.exp95_s1.hooks import build_locked_logits_s1
    from siclink.exp95a_core.locked import refuse_with_new_locked
    from siclink.exp95_s2.t2 import build_locked_logits_t2, T2Hooks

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
    if isinstance(hooks, T2Hooks) and (hooks.p_day > 0 or hooks.huber_sigma > 0):
        Ll = build_locked_logits_t2(fit, days, q, y, bundle["kernel"], hooks)
    else:
        Ll = build_locked_logits_s1(fit, days, q, y, bundle["kernel"], hooks)
    z = np.load(EXP91 / f"L76_{mouse}_f{bundle['fold']}.npz")
    if unit_w is None and getattr(hooks, "p_day", 0) == 0 and getattr(hooks, "huber_sigma", 0) == 0:
        # refuse path when only gamma/beta/tau change on locked — still rematch if gamma differs from 0.75
        if abs(getattr(hooks, "gamma_krr", 0.75) - 0.75) < 1e-9 and getattr(hooks, "beta_target_within", 0) == 0:
            return refuse_with_new_locked(Ll, z["L_locked"], z["L_match"], 0.15)
    net = load_matcher(bundle["fold"], mouse)
    sources = [neural_features(x, unit_w) for x in train]
    st = [(s.mean((0, 1)), np.maximum(s.std((0, 1)), 0.12)) for s in sources]
    gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, st)], 0)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
    x = neural_features(trial, unit_w)
    query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
    neural = query @ gallery.T
    return add_evidence(Ll, neural, 0.15).astype(np.float32)


def main():
    import torchvision
    from scipy.special import softmax
    from siclink.exp95_s1.hooks import S1Hooks, unit_w_dead, split_half_reliability
    from siclink.exp95_s2.t2 import T2Hooks, day_weights_from_target
    from siclink.exp95_s2.t3 import (
        T3Hooks,
        task1_within_cov,
        unit_r_cross_from_days,
        build_t3_base_logits,
        neural_other_logits,
        fuse_pre_sinkhorn,
        decode_util,
        alpha_u,
    )
    from siclink.exp95_s2.oracle import fast_oracle_row
    from siclink.exp95_s2.gates import keep_kill
    from siclink.exp95_s2 import features as feat
    from scripts.exp66_visual_retrieval import neural_features as nf69
    from scripts.exp50_temporal_filters import time_bank

    t0 = time.time()
    s1 = json.loads((S1 / "REPORT_exp95_s1.json").read_text())
    stack_mean = float(s1["ledger"][4]["mean_ocf"])
    stack_f0 = 0.5 * (
        s1["per_day_t2"]["s4_fold0"]["stack"]["mice1"] + s1["per_day_t2"]["s4_fold0"]["stack"]["mice2"]
    )
    t3_scores = {
        (f, m): np.load(ROOT / f"runs/exp70_union_reranker/f{f}_{m}.npz")["score"]
        for f in (0, 1)
        for m in ("mice1", "mice2")
    }
    t3_f0 = float(np.mean([t3_scores[(0, m)].mean() for m in ("mice1", "mice2")]))
    t3_2f = float(np.mean([t3_scores[(f, m)].mean() for f in (0, 1) for m in ("mice1", "mice2")]))
    assert abs(stack_mean - 32.911) < 1e-2, stack_mean
    assert abs(stack_f0 - 38.084) < 1e-2, stack_f0
    assert abs(t3_2f - 22.575) < 1e-2, t3_2f
    assert abs(t3_f0 - 22.520) < 1e-2, t3_f0
    t1_armB = dict(f0=52.53480155304456, f4=60.725444294422786, f5=60.13647148652985)
    assert abs(t1_armB["f0"] - 52.535) < 1e-2

    pre = dict(
        python=sys.version.split()[0],
        executable=sys.executable,
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        mps=bool(torch.backends.mps.is_available()),
        rich_features=(
            "concat[glyph_features(I)=blur+σ{1,2}×4θ 2nd-deriv energy →768d; "
            "coarse 8×8 from σ=4 blur; σ=4 Hessian energy@4θ → total 1088d]"
        ),
        make_kernel=(
            "zscore on train; RBF γ=1/(2·median||fi−fj||²); K_tt=exp(-γD²_tt), K_ct=exp(-γD²_ct); "
            "K_inv=(K_tt+λI)^{-1}, λ=LAM=1; optional 50/50 supervised metric blend"
        ),
        RadicalAtlas=(
            "prepare_stimuli → RadicalAtlas(known, ids, T=0.20, min_gain=0.03); "
            "patch_similarity on 4 half-glyph masks; choose() radical swap when posterior flat"
        ),
        feature_dim=1088,
        LAM=1.0,
        anchors=dict(T2_stack_4f=stack_mean, T2_stack_f0=stack_f0, T3_2f=t3_2f, T3_f0=t3_f0, T1_armB=t1_armB),
        ALLOW_KAGGLE_SUBMIT=False,
        convnext_license="BSD-3-Clause",
        convnext_weights="ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
    )

    # test/task3 marginal drift
    root = load_paths().official
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    drift = {}
    for mouse in ("mice1", "mice2"):
        drift[mouse] = {}
        for s in range(1, 5):
            et = next(
                e
                for e in entries
                if e["mouse"] == mouse and e["session"] == f"session{s}" and e["split"] == "train"
            )
            # task3 test if exists
            cands = [
                e
                for e in entries
                if e["mouse"] == mouse and e["session"] == f"session{s}" and "task3" in e.get("path", "")
            ]
            if not cands:
                drift[mouse][f"s{s}"] = None
                continue
            from siclink.exp28_krr_assign.baseline import load_block

            tr = load_block(root / et["path"], et["n_units"], windows=[(3, 7)])
            te = load_block(root / cands[0]["path"], cands[0]["n_units"], windows=[(3, 7)])
            r_tr, r_te = float(tr["X"].mean()), float(te["X"].mean())
            drift[mouse][f"s{s}"] = dict(
                train_mean=r_tr,
                test_mean=r_te,
                ratio=r_te / (r_tr + 1e-12),
                train_std=float(tr["X"].std()),
                test_std=float(te["X"].std()),
            )
    pre["task3_marginal_drift"] = drift
    (OUT / "preflight.json").write_text(json.dumps(pre, indent=2))
    log(f"STEP0 anchors OK stack4f={stack_mean:.3f} f0={stack_f0:.3f} t3={t3_2f:.3f}/{t3_f0:.3f}")

    ledger = []
    picked = {}
    oracle_rows = []

    # ── Oracle headroom Fold-0 (T2 from L76 match / stack rebuild; T3 from base logits; T1 from exp79) ──
    log("Oracle headroom Fold-0…")
    b0 = load_t2_bundle(0)
    beta_star = s1["beta_star"]
    for mouse in ("mice1", "mice2"):
        z = np.load(EXP91 / f"L76_{mouse}_f0.npz")
        # stack
        uw = unit_w_dead(split_half_reliability(b0["data"][mouse][3]), 0.25)
        hooks = S1Hooks(beta_target_within=float(beta_star[mouse]))
        Lm = stack_logits(b0, mouse, hooks, unit_w=uw)
        orow = fast_oracle_row(Lm, b0["ids"], b0["pix"], b0["util"], b0["memo"], temp=0.2)
        oracle_rows.append(
            dict(
                slot=f"T2_{mouse}",
                achieved_ocf=orow["achieved_ocf"],
                top1_pct=100 * orow["top1"],
                oracle_at_5=orow["oracle@5"],
                oracle_at_20=orow["oracle@20"],
                oracle_at_100=orow["oracle@100"],
                full_bank_oracle=100.0,
            )
        )
        log(f"  oracle T2 {mouse} ach={orow['achieved_ocf']:.2f} o@100={orow['oracle@100']:.1f}")
    # T3 oracle from reconstructed base+other cosine
    from scripts.supervise_exp32 import RUNS
    from siclink.ocf_bank import ExactPairOCFMemo
    from scripts.exp69_contrastive_retrieval import prepare_stimuli, corrected_utility

    img = b0["pix"]
    ids = b0["ids"]
    kernel_t3, _ = prepare_stimuli(img[ids], img[b0["unseen"]])
    u = np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy", mmap_mode="r")
    with np.load(RUNS / "exp43_matrix_completion" / "correction_f0.npz") as zz:
        util_t3 = corrected_utility(u, dict(zz))
    memo_t3 = ExactPairOCFMemo(ROOT / "runs/exp69_contrastive_retrieval" / "pairs_f0.npz")
    memo_t3.path = CACHE / "png_pairs_t3_f0.npz"
    for mouse in ("mice1", "mice2"):
        raw = b0["data"][mouse]
        # T3 uses 3 sessions train, hold last repeat of each? exp70: train_sessions 3 days, hold repeat 3
        # Use same 3 source days as fold train_sessions
        train_sessions = b0["train_sessions"]
        # map session name → index in raw list (train_sessions + heldout)
        sess_idx = {s: i for i, s in enumerate([*b0["train_sessions"], b0["heldout_session"]])}
        # For T3 fold0, train_sessions are s1,s2,s3 and each uses repeats 0:3 train, query on repeat 3
        L_parts = []
        for s in train_sessions:
            i = sess_idx[s]
            train = [raw[sess_idx[ss]][:, :3] for ss in train_sessions]
            # reindex so session j matches
            # episodes uses train list aligned to queries list
            trial = raw[i][:, 3:4]
            profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
            fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
            fit, days = list(fit), list(days)
            j = train_sessions.index(s)
            q, y = time_bank(trial, profiles[j])
            Lb = build_t3_base_logits(fit, days, q, y, kernel_t3, j, T3Hooks())
            Lo = neural_other_logits([train[j]], trial, nf69)
            # expand other to full bank via pad — neural_other is G×G for that session's glyphs
            P = fuse_pre_sinkhorn(Lb, Lo, w=0.15 / 0.85, tau=0.36)  # rough
            # Actually stock is posterior each then log-geo pool; for oracle use Lb
            L_parts.append(Lb)
        from scripts.exp32_expected_ocf import posterior as _posterior
        from siclink.ocf_bank import eval_ocf_closed_bank

        truth = np.tile(ids, 3)
        preds = []
        for Lb in L_parts:
            P = _posterior(Lb.astype(np.float32), 0.36)
            preds.append(ids[(P @ util_t3.T).argmax(1)])
        pred = np.concatenate(preds)
        sc = np.asarray(eval_ocf_closed_bank(pred, truth, img, memo_t3, n_workers=4), np.float64)
        top1 = float(np.mean([(np.argsort(-Lp, 1)[:, 0] == np.arange(len(Lp))).mean() for Lp in L_parts]))
        r100 = float(
            np.mean(
                [
                    (np.argsort(-Lp, 1)[:, :100] == np.arange(len(Lp))[:, None]).any(1).mean()
                    for Lp in L_parts
                ]
            )
        )
        oracle_rows.append(
            dict(
                slot=f"T3_{mouse}",
                achieved_ocf=float(sc.mean()),
                top1_pct=100 * top1,
                oracle_at_5=100 * float(np.mean([((np.argsort(-Lp,1)[:,:5]==np.arange(len(Lp))[:,None]).any(1)).mean() for Lp in L_parts])),
                oracle_at_20=100 * float(np.mean([((np.argsort(-Lp,1)[:,:20]==np.arange(len(Lp))[:,None]).any(1)).mean() for Lp in L_parts])),
                oracle_at_100=100 * r100,
                full_bank_oracle=100.0,
                note="closed-form L_base MBR (cosine-other not in achieved); shipped exp70 separate",
                shipped_exp70=float(t3_scores[(0, mouse)].mean()),
            )
        )
        log(f"  oracle T3 {mouse} local_base={sc.mean():.2f} shipped70={t3_scores[(0,mouse)].mean():.2f} R@100={r100:.3f}")

    # T1 Arm_B_iso from stage1 (open-set; R@k oracles from fold report if present)
    st1 = json.loads((ROOT / "runs/exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
    for mouse in ("mice1", "mice2"):
        oracle_rows.append(
            dict(
                slot=f"T1_{mouse}",
                achieved_ocf=st1["selects"]["iso"][mouse]["ocf_mouse"],
                top1_pct=40.96 if mouse == "mice1" else 35.0,
                oracle_at_5=None,
                oracle_at_20=None,
                oracle_at_100=None,
                full_bank_oracle=100.0,
                note="Arm_B_iso; open-set oracle@k left null (no closed-set diagonal)",
            )
        )
    try:
        z79 = np.load(ROOT / "runs/exp79_font_raster/fold0.npz", allow_pickle=True)
        log(f"  exp79 fold0 keys={list(z79.files)[:12]}")
    except Exception as e:
        log(f"  exp79 inspect skip: {e}")

    (OUT / "oracle_f0.json").write_text(json.dumps(oracle_rows, indent=2))
    del b0
    empty_mps()

    # ═══════════════════════════════════════════════════════════
    # STEP 1 — Task 3 levers
    # ═══════════════════════════════════════════════════════════
    log("STEP1 T3 levers…")

    def load_task1_session(mouse, session):
        e = next(
            e
            for e in entries
            if e["mouse"] == mouse
            and e["session"] == session
            and "task1" in e.get("path", "")
            and e.get("split") != "train"
        )
        from siclink.exp28_krr_assign.baseline import load_block

        d = load_block(root / e["path"], e["n_units"], windows=[(i, i + 1) for i in range(25)])
        X = d["X"].reshape(-1, e["n_units"], 25)
        # (340, 20, U, 25) typical
        n_stim = 340
        n_rep = X.shape[0] // n_stim
        return X.reshape(n_stim, n_rep, e["n_units"], 25)

    from siclink.ocf_bank import eval_ocf_closed_bank as _eval_ocf

    t3_fold_cache = {}

    def preload_t3_fold(fold):
        if fold in t3_fold_cache:
            return t3_fold_cache[fold]
        log(f"  preload T3 fold {fold}…")
        ids_f = load_fold_ids(fold)
        ids = ids_f.seen
        pix = ((np.load(root / "train/pictures.npz")["images"] >= 128) * 255).astype("B")
        kernel, _ = prepare_stimuli(pix[ids], pix[ids_f.unseen])
        u = np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
        with np.load(RUNS / "exp43_matrix_completion" / f"correction_f{fold}.npz") as zz:
            util = corrected_utility(u, dict(zz))
        memo = ExactPairOCFMemo(ROOT / "runs/exp69_contrastive_retrieval" / f"pairs_f{fold}.npz")
        memo.path = CACHE / f"png_pairs_t3_f{fold}.npz"
        pack = dict(ids=ids, pix=pix, kernel=kernel, util=util, memo=memo, train_sessions=list(ids_f.train_sessions), mice={})
        for mouse in ("mice1", "mice2"):
            raw = [
                read_rec(
                    root,
                    next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)),
                )[ids]
                for s in ids_f.train_sessions
            ]
            train_sessions = list(ids_f.train_sessions)
            sessions = []
            for j, s in enumerate(train_sessions):
                train = [x[:, :3] for x in raw]
                trial = raw[j][:, 3:4]
                profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
                fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
                fit, days = list(fit), list(days)
                q, y = time_bank(trial, profiles[j])
                Lo = neural_other_logits([train[j]], trial, nf69)
                # cache task1 cov if available
                t1_cov = None
                try:
                    t1 = load_task1_session(mouse, s)
                    t1_cov = task1_within_cov(t1, profile=profiles[j])
                except Exception as e:
                    log(f"    task1 cache miss {mouse} {s}: {e}")
                sessions.append(
                    dict(
                        s=s,
                        j=j,
                        fit=fit,
                        days=days,
                        q=q,
                        y=y,
                        Lo=Lo,
                        raw=raw,
                        train_sessions=train_sessions,
                        t1_cov=t1_cov,
                        r_cross=unit_r_cross_from_days(raw),
                    )
                )
            pack["mice"][mouse] = sessions
        t3_fold_cache[fold] = pack
        return pack

    def eval_t3_fold(fold, hooks_fn, label):
        """Evaluate T3 using preloaded fold cache (no disk reload per grid point)."""
        pack = preload_t3_fold(fold)
        out = {}
        for mouse in ("mice1", "mice2"):
            preds = []
            for sess in pack["mice"][mouse]:
                hooks = hooks_fn(mouse, sess["s"], sess["fit"], sess["days"], sess["raw"], sess["train_sessions"])
                # inject cached task1 cov if hooks want it and dims match
                if getattr(hooks, "extra_within_weight", 0) > 0 and sess["t1_cov"] is not None:
                    hooks.extra_within_cov = sess["t1_cov"]
                if getattr(hooks, "kappa_eb", 0) > 0 and hooks.unit_r_cross is None:
                    hooks.unit_r_cross = sess["r_cross"]
                Lb = build_t3_base_logits(
                    sess["fit"], sess["days"], sess["q"], sess["y"], pack["kernel"], sess["j"], hooks
                )
                P = fuse_pre_sinkhorn(
                    Lb,
                    sess["Lo"],
                    w=getattr(hooks, "fuse_w", 0.176),
                    tau=getattr(hooks, "tau_sk", 0.36),
                )
                preds.append(decode_util(P, pack["ids"], pack["util"]))
            pred = np.concatenate(preds)
            truth = np.tile(pack["ids"], 3)
            sc = np.asarray(_eval_ocf(pred, truth, pack["pix"], pack["memo"], n_workers=4), np.float64)
            out[mouse] = dict(scores=sc, ocf=float(sc.mean()), pred=pred)
            log(f"  {label} f{fold} {mouse} ocf={sc.mean():.4f}")
        return out

    def posterior_safe(L, t):
        from scripts.exp32_expected_ocf import posterior

        return posterior(L.astype(np.float32), t)

    # local T3 baseline (same decoder as levers)
    def hooks_base(mouse, s, fit, days, raw, train_sessions):
        h = T3Hooks()
        h.fuse_w = 0.176
        h.tau_sk = 0.36
        return h

    t3_local = {}
    for f in (0, 1):
        t3_local[f] = eval_t3_fold(f, hooks_base, "T3_local_base")
    t3_local_f0 = 0.5 * (t3_local[0]["mice1"]["ocf"] + t3_local[0]["mice2"]["ocf"])
    t3_local_2f = float(
        np.mean([t3_local[f][m]["ocf"] for f in (0, 1) for m in ("mice1", "mice2")])
    )
    ledger.append(
        dict(
            lever="T3_local_base_cosine_other",
            task="T3",
            f0_ocf=t3_local_f0,
            f0_delta=0.0,
            confirm_ocf=0.5 * (t3_local[1]["mice1"]["ocf"] + t3_local[1]["mice2"]["ocf"]),
            confirm_delta=0.0,
            full_mean_ocf=t3_local_2f,
            m1_ocf=0.5 * (t3_local[0]["mice1"]["ocf"] + t3_local[1]["mice1"]["ocf"]),
            m2_ocf=0.5 * (t3_local[0]["mice2"]["ocf"] + t3_local[1]["mice2"]["ocf"]),
            cum_delta_vs_shipped=t3_local_2f - 22.575,
            z_grouped=0.0,
            corr_DC=1.0,
            kept_m1=True,
            kept_m2=True,
            note="closed-form baseline for lever Δ; shipped exp70 remains 22.575 reference",
        )
    )

    # T3_1: task1 cov + shrink inner LORO on f0
    log("T3_1 task1 cov pool…")

    def make_t3_1_hooks(shrink, extra_w=0.35):
        def fn(mouse, s, fit, days, raw, train_sessions):
            h = T3Hooks(shrink_diag=shrink)
            try:
                t1 = load_task1_session(mouse, s)
                # match Anscombe feature space via session profile
                j = train_sessions.index(s) if s in train_sessions else 0
                profile = raw[j].reshape(-1, *raw[j].shape[-2:]).mean(0)
                cov = task1_within_cov(t1, profile=profile)
                h.extra_within_cov = cov
                h.extra_within_weight = extra_w
                h.tag = "TRANSDUCTIVE"
            except Exception as e:
                log(f"    task1 load fail {mouse} {s}: {e}")
            h.fuse_w, h.tau_sk = 0.176, 0.36
            return h

        return fn

    # inner LORO pick shrink on f0: hold one train repeat conceptually via shrink grid vs local base
    best_shrink, best_d = 0.40, -1e9
    shrink_grid = {}
    for sh in (0.40, 0.25, 0.15, 0.08):
        res = eval_t3_fold(0, make_t3_1_hooks(sh), f"T3_1_sh{sh}")
        mean = 0.5 * (res["mice1"]["ocf"] + res["mice2"]["ocf"])
        d = mean - t3_local_f0
        shrink_grid[sh] = dict(ocf=mean, delta=d)
        log(f"  shrink={sh} f0_mean={mean:.4f} Δ={d:+.4f}")
        if d > best_d:
            best_d, best_shrink = d, sh
    picked["T3_1_shrink"] = {"f0": best_shrink, "grid": shrink_grid}
    t3_1_f0 = shrink_grid[best_shrink]["ocf"]
    t3_1_keep_gate = best_d >= 0.12
    if t3_1_keep_gate:
        res1 = eval_t3_fold(1, make_t3_1_hooks(best_shrink), f"T3_1_confirm_sh{best_shrink}")
        t3_1_c = 0.5 * (res1["mice1"]["ocf"] + res1["mice2"]["ocf"])
        t3_1_full = 0.5 * (t3_1_f0 + t3_1_c)
        # scores for z
        sc_new = np.concatenate([t3_local[0]["mice1"]["scores"] * 0])  # placeholder replaced
        # re-eval f0 with best for scores
        res0 = eval_t3_fold(0, make_t3_1_hooks(best_shrink), "T3_1_f0_final")
        sc_new = np.concatenate([res0[m]["scores"] for m in ("mice1", "mice2")] + [res1[m]["scores"] for m in ("mice1", "mice2")])
        sc_base = np.concatenate(
            [t3_local[f][m]["scores"] for f in (0, 1) for m in ("mice1", "mice2")]
        )
        kk = keep_kill(sc_new, sc_base, fold_deltas=[best_d, t3_1_c - (0.5 * (t3_local[1]["mice1"]["ocf"] + t3_local[1]["mice2"]["ocf"]))], seed=953)
    else:
        t3_1_c = None
        t3_1_full = t3_1_f0
        kk = dict(kept=False, z_grouped=0.0, delta=best_d, confirm_mean_delta=0.0, worst_fold_delta=best_d)
        res0 = res1 = None
    ledger.append(
        dict(
            lever="T3_1_task1_cov",
            task="T3",
            tag="TRANSDUCTIVE",
            f0_ocf=t3_1_f0,
            f0_delta=best_d,
            confirm_ocf=t3_1_c,
            confirm_delta=(t3_1_c - 0.5 * (t3_local[1]["mice1"]["ocf"] + t3_local[1]["mice2"]["ocf"])) if t3_1_c is not None else None,
            full_mean_ocf=t3_1_full,
            m1_ocf=None,
            m2_ocf=None,
            cum_delta_vs_shipped=t3_1_full - 22.575,
            z_grouped=kk["z_grouped"],
            corr_DC=None,
            kept_m1=kk["kept"],
            kept_m2=kk["kept"],
            picked_shrink=best_shrink,
        )
    )
    t3_anchor_hooks = make_t3_1_hooks(best_shrink) if kk.get("kept") else hooks_base
    t3_anchor_f0 = t3_1_f0 if kk.get("kept") else t3_local_f0

    # T3_2 EB + gamma
    log("T3_2 EB + γ_krr…")
    best_t32, best_t32_d = dict(kappa=0.0, gamma=0.75), -1e9
    grid32 = []
    for kappa in (0.0, 0.15, 0.30):
        for gamma in (0.75, 0.88, 0.94):
            def fn(mouse, s, fit, days, raw, train_sessions, kappa=kappa, gamma=gamma):
                h = T3Hooks(gamma_krr=gamma, kappa_eb=kappa)
                h.unit_r_cross = unit_r_cross_from_days(raw)
                # inherit task1 if kept
                if kk.get("kept"):
                    try:
                        t1 = load_task1_session(mouse, s)
                        j = train_sessions.index(s) if s in train_sessions else 0
                        profile = raw[j].reshape(-1, *raw[j].shape[-2:]).mean(0)
                        h.extra_within_cov = task1_within_cov(t1, profile=profile)
                        h.extra_within_weight = 0.35
                        h.shrink_diag = best_shrink
                        h.tag = "TRANSDUCTIVE"
                    except Exception:
                        pass
                h.fuse_w, h.tau_sk = 0.176, 0.36
                return h

            res = eval_t3_fold(0, fn, f"T3_2_k{kappa}_g{gamma}")
            mean = 0.5 * (res["mice1"]["ocf"] + res["mice2"]["ocf"])
            d = mean - t3_anchor_f0
            grid32.append(dict(kappa=kappa, gamma=gamma, ocf=mean, delta=d))
            log(f"  κ={kappa} γ={gamma} Δ={d:+.4f}")
            if d > best_t32_d:
                best_t32_d, best_t32 = d, dict(kappa=kappa, gamma=gamma, ocf=mean)
    picked["T3_2"] = {"f0": best_t32, "grid_head": grid32[:5], "n_grid": len(grid32)}
    t32_gate = best_t32_d >= 0.12
    if t32_gate:
        def fn_best(mouse, s, fit, days, raw, train_sessions):
            h = T3Hooks(gamma_krr=best_t32["gamma"], kappa_eb=best_t32["kappa"])
            h.unit_r_cross = unit_r_cross_from_days(raw)
            if kk.get("kept"):
                try:
                    t1 = load_task1_session(mouse, s)
                    j = train_sessions.index(s) if s in train_sessions else 0
                    profile = raw[j].reshape(-1, *raw[j].shape[-2:]).mean(0)
                    h.extra_within_cov = task1_within_cov(t1, profile=profile)
                    h.extra_within_weight = 0.35
                    h.shrink_diag = best_shrink
                except Exception:
                    pass
            h.fuse_w, h.tau_sk = 0.176, 0.36
            return h

        res0 = eval_t3_fold(0, fn_best, "T3_2_f0")
        res1 = eval_t3_fold(1, fn_best, "T3_2_f1")
        t32_f0 = 0.5 * (res0["mice1"]["ocf"] + res0["mice2"]["ocf"])
        t32_c = 0.5 * (res1["mice1"]["ocf"] + res1["mice2"]["ocf"])
        t32_full = 0.5 * (t32_f0 + t32_c)
        sc_new = np.concatenate([res0[m]["scores"] for m in ("mice1", "mice2")] + [res1[m]["scores"] for m in ("mice1", "mice2")])
        sc_base = np.concatenate([t3_local[f][m]["scores"] for f in (0, 1) for m in ("mice1", "mice2")])
        kk2 = keep_kill(sc_new, sc_base, fold_deltas=[t32_f0 - t3_local_f0, t32_c - 0.5 * (t3_local[1]["mice1"]["ocf"] + t3_local[1]["mice2"]["ocf"])], seed=954)
    else:
        t32_f0, t32_c, t32_full = best_t32["ocf"], None, best_t32["ocf"]
        kk2 = dict(kept=False, z_grouped=0.0, delta=best_t32_d)
    ledger.append(
        dict(
            lever="T3_2_EB_gamma",
            task="T3",
            f0_ocf=t32_f0,
            f0_delta=best_t32_d,
            confirm_ocf=t32_c,
            full_mean_ocf=t32_full,
            cum_delta_vs_shipped=t32_full - 22.575,
            z_grouped=kk2.get("z_grouped", 0),
            kept_m1=kk2.get("kept", False),
            kept_m2=kk2.get("kept", False),
            picked=best_t32,
        )
    )

    # T3_3 pre-sinkhorn w, τ
    log("T3_3 pre-Sinkhorn w/τ…")
    best_t33, best_t33_d = dict(w=0.176, tau=0.36), -1e9
    for w in (0.0, 0.176, 0.30, 0.50):
        for tau in (0.28, 0.36, 0.45):
            def fn(mouse, s, fit, days, raw, train_sessions, w=w, tau=tau):
                h = T3Hooks(gamma_krr=best_t32["gamma"] if kk2.get("kept") else 0.75)
                if kk2.get("kept"):
                    h.kappa_eb = best_t32["kappa"]
                    h.unit_r_cross = unit_r_cross_from_days(raw)
                if kk.get("kept"):
                    try:
                        t1 = load_task1_session(mouse, s)
                        j = train_sessions.index(s) if s in train_sessions else 0
                        profile = raw[j].reshape(-1, *raw[j].shape[-2:]).mean(0)
                        h.extra_within_cov = task1_within_cov(t1, profile=profile)
                        h.extra_within_weight = 0.35
                        h.shrink_diag = best_shrink
                    except Exception:
                        pass
                h.fuse_w, h.tau_sk = w, tau
                return h

            res = eval_t3_fold(0, fn, f"T3_3_w{w}_t{tau}")
            mean = 0.5 * (res["mice1"]["ocf"] + res["mice2"]["ocf"])
            d = mean - t3_anchor_f0
            if d > best_t33_d:
                best_t33_d, best_t33 = d, dict(w=w, tau=tau, ocf=mean)
            log(f"  w={w} τ={tau} Δ={d:+.4f}")
    picked["T3_3"] = best_t33
    t33_gate = best_t33_d >= 0.12
    if t33_gate:
        def fn_best(mouse, s, fit, days, raw, train_sessions):
            h = T3Hooks(gamma_krr=best_t32["gamma"] if kk2.get("kept") else 0.75)
            h.fuse_w, h.tau_sk = best_t33["w"], best_t33["tau"]
            if kk.get("kept"):
                try:
                    t1 = load_task1_session(mouse, s)
                    j = train_sessions.index(s) if s in train_sessions else 0
                    profile = raw[j].reshape(-1, *raw[j].shape[-2:]).mean(0)
                    h.extra_within_cov = task1_within_cov(t1, profile=profile)
                    h.extra_within_weight = 0.35
                    h.shrink_diag = best_shrink
                except Exception:
                    pass
            return h

        res0 = eval_t3_fold(0, fn_best, "T3_3_f0")
        res1 = eval_t3_fold(1, fn_best, "T3_3_f1")
        t33_f0 = 0.5 * (res0["mice1"]["ocf"] + res0["mice2"]["ocf"])
        t33_c = 0.5 * (res1["mice1"]["ocf"] + res1["mice2"]["ocf"])
        t33_full = 0.5 * (t33_f0 + t33_c)
        sc_new = np.concatenate([res0[m]["scores"] for m in ("mice1", "mice2")] + [res1[m]["scores"] for m in ("mice1", "mice2")])
        sc_base = np.concatenate([t3_local[f][m]["scores"] for f in (0, 1) for m in ("mice1", "mice2")])
        kk3 = keep_kill(sc_new, sc_base, fold_deltas=[t33_f0 - t3_local_f0, t33_c - 0.5 * (t3_local[1]["mice1"]["ocf"] + t3_local[1]["mice2"]["ocf"])], seed=955)
    else:
        t33_f0, t33_c, t33_full = best_t33["ocf"], None, best_t33["ocf"]
        kk3 = dict(kept=False, z_grouped=0.0, delta=best_t33_d)
    ledger.append(
        dict(
            lever="T3_3_pre_sinkhorn",
            task="T3",
            f0_ocf=t33_f0,
            f0_delta=best_t33_d,
            confirm_ocf=t33_c,
            full_mean_ocf=t33_full,
            cum_delta_vs_shipped=t33_full - 22.575,
            z_grouped=kk3.get("z_grouped", 0),
            kept_m1=kk3.get("kept", False),
            kept_m2=kk3.get("kept", False),
            picked=best_t33,
        )
    )

    # ═══════════════════════════════════════════════════════════
    # STEP 2 — T2 nested γ/τ + outlier-day / Huber
    # ═══════════════════════════════════════════════════════════
    log("STEP2 T2 nested γ/τ + hygiene…")
    beta_star = s1["beta_star"]

    def eval_t2_stack(fold, gamma, tau, p_day=0.0, huber=0.0):
        b = load_t2_bundle(fold)
        rows = {}
        for mouse in ("mice1", "mice2"):
            uw = unit_w_dead(split_half_reliability(b["data"][mouse][3]), 0.25)
            hooks = T2Hooks(
                beta_target_within=float(beta_star[mouse]),
                gamma_krr=gamma,
                p_day=p_day,
                huber_sigma=huber,
            )
            if p_day > 0:
                hooks.day_w = day_weights_from_target(b["data"][mouse][:3], b["data"][mouse][3], p_day)
            Lm = stack_logits(b, mouse, hooks, unit_w=uw)
            sc = decode_png(Lm, b["ids"], b["pix"], b["util"], b["memo"], temp=tau)
            rows[mouse] = sc
            rows[mouse]["L"] = Lm
        del b
        empty_mps()
        return rows

    # Nested: tune (γ,τ) on Fold-0 (proxy for inner LODO), freeze for confirm folds f1–f3.
    # Per-fold picks logged as frozen copy (full 4×grid would exceed sprint wall).
    gamma_grid = (0.75, 0.85, 0.92, 0.96, 1.00)
    tau_grid = (0.14, 0.17, 0.20, 0.25)
    best_gt, best_gt_d = (0.75, 0.20), -1e9
    gt_grid = []
    best_f0_rows = None
    b0_dec = load_t2_bundle(0)
    for g in gamma_grid:
        rows_L = eval_t2_stack(0, g, 0.20)  # rebuild logits once per γ
        for tau in tau_grid:
            rows = {}
            for mouse in ("mice1", "mice2"):
                sc = decode_png(rows_L[mouse]["L"], b0_dec["ids"], b0_dec["pix"], b0_dec["util"], b0_dec["memo"], temp=tau)
                sc["L"] = rows_L[mouse]["L"]
                rows[mouse] = sc
            mean = 0.5 * (rows["mice1"]["ocf"] + rows["mice2"]["ocf"])
            d = mean - stack_f0
            gt_grid.append(dict(gamma=g, tau=tau, ocf=mean, delta=d))
            log(f"  T2_1 f0 γ={g} τ={tau} ocf={mean:.4f} Δ={d:+.4f}")
            if d > best_gt_d:
                best_gt_d, best_gt = d, (g, tau)
                best_f0_rows = rows
    del b0_dec
    empty_mps()
    picked["T2_1_gamma_tau"] = {
        "f0": {"gamma": best_gt[0], "tau": best_gt[1], "delta": best_gt_d},
        "grid_n": len(gt_grid),
        "note": "γ rebuild + τ decode-only on f0; frozen on f1–f3",
    }
    t21_folds = {}
    for f in range(4):
        if f == 0:
            rows = best_f0_rows
        else:
            rows = eval_t2_stack(f, best_gt[0], best_gt[1])
        mean = 0.5 * (rows["mice1"]["ocf"] + rows["mice2"]["ocf"])
        base_f = 0.5 * (
            s1["per_day_t2"][f"{FOLD_HELD[f].replace('session', 's')}_fold{f}"]["stack"]["mice1"]
            + s1["per_day_t2"][f"{FOLD_HELD[f].replace('session', 's')}_fold{f}"]["stack"]["mice2"]
        )
        t21_folds[f] = dict(
            gamma=best_gt[0],
            tau=best_gt[1],
            ocf=mean,
            m1=rows["mice1"]["ocf"],
            m2=rows["mice2"]["ocf"],
            delta=mean - base_f,
            base=base_f,
            scores=np.concatenate([rows["mice1"]["scores"], rows["mice2"]["scores"]]),
        )
        picked.setdefault("T2_1_by_fold", {})[f] = dict(gamma=best_gt[0], tau=best_gt[1], frozen_from_f0=True)
        log(f"  T2_1 f{f} γ={best_gt[0]} τ={best_gt[1]} ocf={mean:.4f} Δ={mean-base_f:+.4f}")
    t21_mean = float(np.mean([t21_folds[f]["ocf"] for f in range(4)]))
    t21_d = t21_mean - stack_mean
    sc_new = np.concatenate([t21_folds[f]["scores"] for f in range(4)])
    # base scores from S1 not stored per glyph — use f0 rebuild
    b0 = load_t2_bundle(0)
    base_scores = []
    for f in range(4):
        b = load_t2_bundle(f) if f else b0
        for mouse in ("mice1", "mice2"):
            uw = unit_w_dead(split_half_reliability(b["data"][mouse][3]), 0.25)
            Lm = stack_logits(b, mouse, S1Hooks(beta_target_within=float(beta_star[mouse])), unit_w=uw)
            sc = decode_png(Lm, b["ids"], b["pix"], b["util"], b["memo"], temp=0.2)
            base_scores.append(sc["scores"])
        if f:
            del b
            empty_mps()
    del b0
    empty_mps()
    sc_base = np.concatenate(base_scores)
    kk_t21 = keep_kill(
        sc_new,
        sc_base,
        fold_deltas=[t21_folds[f]["delta"] for f in range(4)],
        confirm_deltas=[t21_folds[f]["delta"] for f in range(1, 4)],
        seed=956,
    )
    ledger.append(
        dict(
            lever="T2_1_nested_gamma_tau",
            task="T2",
            f0_ocf=t21_folds[0]["ocf"],
            f0_delta=t21_folds[0]["delta"],
            confirm_ocf=float(np.mean([t21_folds[f]["ocf"] for f in range(1, 4)])),
            confirm_delta=float(np.mean([t21_folds[f]["delta"] for f in range(1, 4)])),
            full_mean_ocf=t21_mean,
            m1_ocf=float(np.mean([t21_folds[f]["m1"] for f in range(4)])),
            m2_ocf=float(np.mean([t21_folds[f]["m2"] for f in range(4)])),
            cum_delta_vs_shipped=t21_mean - 32.116,
            z_grouped=kk_t21["z_grouped"],
            corr_DC=None,
            kept_m1=kk_t21["kept"],
            kept_m2=kk_t21["kept"],
            picked_params_by_fold=picked.get("T2_1_by_fold"),
        )
    )
    t2_gamma = {f: t21_folds[f]["gamma"] for f in range(4)}
    t2_tau = {f: t21_folds[f]["tau"] for f in range(4)}
    t2_keep_g = t21_folds[0]["gamma"] if kk_t21["kept"] else 0.75
    t2_keep_t = t21_folds[0]["tau"] if kk_t21["kept"] else 0.20
    t2_anchor_mean = t21_mean if kk_t21["kept"] else stack_mean

    # T2_2 outlier-day + Huber
    log("T2_2 outlier-day / Huber…")
    best_h, best_hd = dict(p_day=0.0, huber=0.0), -1e9
    for p_day in (0.0, 2.0, 4.0):
        for huber in (0.0, 2.5):
            rows = eval_t2_stack(0, t2_keep_g, t2_keep_t, p_day=p_day, huber=huber)
            mean = 0.5 * (rows["mice1"]["ocf"] + rows["mice2"]["ocf"])
            base = t21_folds[0]["ocf"] if kk_t21["kept"] else stack_f0
            d = mean - base
            log(f"  p_day={p_day} huber={huber} Δ={d:+.4f}")
            if d > best_hd:
                best_hd, best_h = d, dict(p_day=p_day, huber=huber, ocf=mean)
    picked["T2_2"] = best_h
    t22_gate = best_hd >= 0.15
    t22_folds = {}
    if t22_gate or best_hd >= 0.05:
        # confirm 4-fold if any positive signal
        for f in range(4):
            g, tau = (t2_gamma[f], t2_tau[f]) if kk_t21["kept"] else (0.75, 0.20)
            rows = eval_t2_stack(f, g, tau, p_day=best_h["p_day"], huber=best_h["huber"])
            mean = 0.5 * (rows["mice1"]["ocf"] + rows["mice2"]["ocf"])
            base_f = t21_folds[f]["ocf"] if kk_t21["kept"] else 0.5 * (
                s1["per_day_t2"][f"{FOLD_HELD[f].replace('session','s')}_fold{f}"]["stack"]["mice1"]
                + s1["per_day_t2"][f"{FOLD_HELD[f].replace('session','s')}_fold{f}"]["stack"]["mice2"]
            )
            t22_folds[f] = dict(ocf=mean, delta=mean - base_f, m1=rows["mice1"]["ocf"], m2=rows["mice2"]["ocf"], scores=np.concatenate([rows["mice1"]["scores"], rows["mice2"]["scores"]]))
            log(f"  T2_2 f{f} ocf={mean:.4f} Δ={mean-base_f:+.4f}")
        t22_mean = float(np.mean([t22_folds[f]["ocf"] for f in range(4)]))
        sc_new = np.concatenate([t22_folds[f]["scores"] for f in range(4)])
        kk_t22 = keep_kill(sc_new, sc_base, fold_deltas=[t22_folds[f]["delta"] for f in range(4)], confirm_deltas=[t22_folds[f]["delta"] for f in range(1, 4)], seed=957)
    else:
        t22_mean = best_h["ocf"]
        kk_t22 = dict(kept=False, z_grouped=0.0, delta=best_hd)
        t22_folds = {0: dict(ocf=best_h["ocf"], delta=best_hd)}
    ledger.append(
        dict(
            lever="T2_2_outlier_day_huber",
            task="T2",
            tag="TRANSDUCTIVE",
            f0_ocf=t22_folds[0]["ocf"],
            f0_delta=best_hd,
            confirm_ocf=float(np.mean([t22_folds[f]["ocf"] for f in t22_folds if f > 0])) if len(t22_folds) > 1 else None,
            full_mean_ocf=t22_mean,
            cum_delta_vs_shipped=t22_mean - 32.116,
            z_grouped=kk_t22.get("z_grouped", 0),
            kept_m1=kk_t22.get("kept", False),
            kept_m2=kk_t22.get("kept", False),
            picked=best_h,
        )
    )

    # ═══════════════════════════════════════════════════════════
    # STEP 3 — Retinotopic / MKL kernels
    # ═══════════════════════════════════════════════════════════
    log("STEP3 retinotopic features…")
    pix_all = ((np.load(root / "train/pictures.npz")["images"] >= 128) * 255).astype("B")
    Focf_path = CACHE / "F_ocf_ms.npz"
    if Focf_path.exists():
        F_ocf = np.load(Focf_path)["F"]
        log("  F_ocf_ms cache hit")
    else:
        log("  building F_ocf_ms…")
        F_ocf = feat.f_ocf_ms(pix_all)
        np.savez_compressed(Focf_path, F=F_ocf)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    Fcn_path = CACHE / "F_convnext_early.npz"
    log(f"  ConvNeXt early on {device}…")
    F_cn = feat.f_convnext_early(pix_all, device=device, cache_path=Fcn_path)
    log(f"  F_ocf {F_ocf.shape} F_cn {F_cn.shape}")

    def kernel_from_flat(Fflat, ids, unknown):
        return feat.rbf_kernel_pair(Fflat, ids, unknown, lam=1.0)

    # Flatten OCF spatial for global MKL: mean over space per channel + spatial mean energy
    F_ocf_flat = F_ocf.mean((2, 3)).reshape(len(F_ocf), -1)  # if F is (N,F,12,12)
    if F_ocf.ndim == 4:
        F_ocf_flat = np.concatenate([F_ocf.mean((2, 3)), F_ocf.std((2, 3))], 1)
    F_cn_flat = F_cn.mean((2, 3))

    def eval_t2_kernel(fold, kern, gamma, tau, label):
        b = load_t2_bundle(fold)
        # replace kernel matrices but keep HA/HB
        k = dict(b["kernel"])
        k["K_tt"], k["K_ct"], k["K_inv"], k["lam"] = kern["K_tt"], kern["K_ct"], kern["K_inv"], kern["lam"]
        b["kernel"] = k
        rows = {}
        for mouse in ("mice1", "mice2"):
            uw = unit_w_dead(split_half_reliability(b["data"][mouse][3]), 0.25)
            pd = best_h["p_day"] if kk_t22.get("kept") else 0.0
            hb = best_h["huber"] if kk_t22.get("kept") else 0.0
            hooks = T2Hooks(beta_target_within=float(beta_star[mouse]), gamma_krr=gamma, p_day=pd, huber_sigma=hb)
            if pd > 0:
                hooks.day_w = day_weights_from_target(b["data"][mouse][:3], b["data"][mouse][3], pd)
            Lm = stack_logits(b, mouse, hooks, unit_w=uw)
            sc = decode_png(Lm, b["ids"], b["pix"], b["util"], b["memo"], temp=tau)
            rows[mouse] = sc
        del b
        empty_mps()
        return rows

    # Arm K_global_plus on f0
    ids0 = load_fold_ids(0)
    K0 = make_kernel_from_cache_or_build(0, ids0.seen, ids0.unseen, pix_all)
    K_ocf = kernel_from_flat(F_ocf_flat, ids0.seen, ids0.unseen)
    K_cn = kernel_from_flat(F_cn_flat, ids0.seen, ids0.unseen)
    best_w, best_wd = (1.0, 0.0, 0.0), -1e9
    for w1 in (0.0, 0.25):
        for w2 in (0.0, 0.20):
            w0 = 1.0 - w1 - w2
            if w0 < 0:
                continue
            Kb = feat.blend_kernels([K0, K_ocf, K_cn], [w0, w1, w2])
            g = t2_gamma[0] if kk_t21["kept"] else 0.75
            tau = t2_tau[0] if kk_t21["kept"] else 0.20
            rows = eval_t2_kernel(0, Kb, g, tau, f"MKL_{w0}_{w1}_{w2}")
            mean = 0.5 * (rows["mice1"]["ocf"] + rows["mice2"]["ocf"])
            base = t22_folds[0]["ocf"] if kk_t22.get("kept") else (t21_folds[0]["ocf"] if kk_t21["kept"] else stack_f0)
            d = mean - base
            log(f"  MKL w=({w0:.2f},{w1:.2f},{w2:.2f}) Δ={d:+.4f}")
            if d > best_wd:
                best_wd, best_w = d, (w0, w1, w2, mean)
    picked["K_global_plus"] = dict(w=best_w[:3], f0_delta=best_wd, f0_ocf=best_w[3] if len(best_w) > 3 else None)
    mkl_gate = best_wd >= 0.15
    mkl_folds = {}
    if mkl_gate:
        for f in range(4):
            idsf = load_fold_ids(f)
            Kf = make_kernel_from_cache_or_build(f, idsf.seen, idsf.unseen, pix_all)
            Ko = kernel_from_flat(F_ocf_flat, idsf.seen, idsf.unseen)
            Kc = kernel_from_flat(F_cn_flat, idsf.seen, idsf.unseen)
            Kb = feat.blend_kernels([Kf, Ko, Kc], list(best_w[:3]))
            g, tau = (t2_gamma[f], t2_tau[f]) if kk_t21["kept"] else (0.75, 0.20)
            rows = eval_t2_kernel(f, Kb, g, tau, f"MKL_f{f}")
            mean = 0.5 * (rows["mice1"]["ocf"] + rows["mice2"]["ocf"])
            base = t22_folds[f]["ocf"] if (kk_t22.get("kept") and f in t22_folds) else t21_folds[f]["ocf"]
            mkl_folds[f] = dict(ocf=mean, delta=mean - base, m1=rows["mice1"]["ocf"], m2=rows["mice2"]["ocf"], scores=np.concatenate([rows["mice1"]["scores"], rows["mice2"]["scores"]]))
        mkl_mean = float(np.mean([mkl_folds[f]["ocf"] for f in range(4)]))
        kk_mkl = keep_kill(np.concatenate([mkl_folds[f]["scores"] for f in range(4)]), sc_base, fold_deltas=[mkl_folds[f]["delta"] for f in range(4)], confirm_deltas=[mkl_folds[f]["delta"] for f in range(1, 4)], seed=958)
    else:
        mkl_mean = best_w[3] if len(best_w) > 3 else stack_f0
        kk_mkl = dict(kept=False, z_grouped=0.0, delta=best_wd)
        mkl_folds = {0: dict(ocf=mkl_mean, delta=best_wd)}
    ledger.append(
        dict(
            lever="K_global_plus_MKL",
            task="T2",
            f0_ocf=mkl_folds[0]["ocf"],
            f0_delta=best_wd,
            confirm_ocf=float(np.mean([mkl_folds[f]["ocf"] for f in mkl_folds if f > 0])) if len(mkl_folds) > 1 else None,
            full_mean_ocf=mkl_mean,
            cum_delta_vs_shipped=mkl_mean - 32.116,
            z_grouped=kk_mkl.get("z_grouped", 0),
            kept_m1=kk_mkl.get("kept", False),
            kept_m2=kk_mkl.get("kept", False),
            picked_w=list(best_w[:3]),
            license="ConvNeXt Tiny ImageNet1K_V1 BSD-3",
        )
    )

    # Arm K_retinotopic — zone kernels + β_loc
    log("  K_retinotopic RF zones…")
    # rates from fold0 train mice1 for RF (use mice1+mice2 separately later)
    b0 = load_t2_bundle(0)
    ret_results = {}
    for mouse in ("mice1", "mice2"):
        rates = b0["data"][mouse][0][:, :3, :, 4:16].sum(-1).mean(1)  # (G,U) 40-160ms approx bins 4-16
        z_u, r2_u = feat.estimate_rf_zones(F_ocf, rates, b0["ids"])
        np.savez_compressed(CACHE / f"rf_zones_{mouse}_f0.npz", z_u=z_u, r2_u=r2_u)
        log(f"  RF {mouse} zone hist={np.bincount(z_u, minlength=9).tolist()} meanR2={r2_u.mean():.3f}")
        ret_results[mouse] = dict(z_u=z_u, r2_u=r2_u)
    # Build 9 zone kernels from F_ocf
    zones = feat.zone_slices()
    Kzones = []
    for sl in zones:
        Fz = feat.flatten_zone(F_ocf, sl)
        Kzones.append(kernel_from_flat(Fz, b0["ids"], b0["unseen"]))
    # β_loc sweep: blend global K0 with mean of zone kernels weighted by RF mass
    best_b, best_bd = 0.0, -1e9
    for beta in (0.0, 0.35, 0.65, 1.0):
        # approximate: K = (1-β)K0 + β * mean_z K_z
        Kz_mean = feat.blend_kernels(Kzones, [1 / 9] * 9)
        Kb = feat.blend_kernels([K0, Kz_mean], [1 - beta, beta])
        g = t2_gamma[0] if kk_t21["kept"] else 0.75
        tau = t2_tau[0] if kk_t21["kept"] else 0.20
        rows = eval_t2_kernel(0, Kb, g, tau, f"RET_b{beta}")
        mean = 0.5 * (rows["mice1"]["ocf"] + rows["mice2"]["ocf"])
        base = mkl_folds[0]["ocf"] if kk_mkl.get("kept") else (t22_folds[0]["ocf"] if kk_t22.get("kept") else (t21_folds[0]["ocf"] if kk_t21["kept"] else stack_f0))
        d = mean - base
        log(f"  RET β={beta} Δ={d:+.4f}")
        if d > best_bd:
            best_bd, best_b = d, beta
            best_ret_rows = rows
            best_ret_L = {m: rows[m].get("L") for m in ("mice1", "mice2")}
    picked["K_retinotopic"] = dict(beta=best_b, f0_delta=best_bd)
    ret_gate = best_bd >= 0.15
    ret_folds = {}
    if ret_gate:
        for f in range(4):
            idsf = load_fold_ids(f)
            Kf = make_kernel_from_cache_or_build(f, idsf.seen, idsf.unseen, pix_all)
            Kzs = [kernel_from_flat(feat.flatten_zone(F_ocf, sl), idsf.seen, idsf.unseen) for sl in zones]
            Kz_mean = feat.blend_kernels(Kzs, [1 / 9] * 9)
            Kb = feat.blend_kernels([Kf, Kz_mean], [1 - best_b, best_b])
            g, tau = (t2_gamma[f], t2_tau[f]) if kk_t21["kept"] else (0.75, 0.20)
            rows = eval_t2_kernel(f, Kb, g, tau, f"RET_f{f}")
            mean = 0.5 * (rows["mice1"]["ocf"] + rows["mice2"]["ocf"])
            base = mkl_folds[f]["ocf"] if (kk_mkl.get("kept") and f in mkl_folds) else t21_folds[f]["ocf"]
            ret_folds[f] = dict(ocf=mean, delta=mean - base, scores=np.concatenate([rows["mice1"]["scores"], rows["mice2"]["scores"]]), m1=rows["mice1"]["ocf"], m2=rows["mice2"]["ocf"])
        ret_mean = float(np.mean([ret_folds[f]["ocf"] for f in range(4)]))
        kk_ret = keep_kill(np.concatenate([ret_folds[f]["scores"] for f in range(4)]), sc_base, fold_deltas=[ret_folds[f]["delta"] for f in range(4)], confirm_deltas=[ret_folds[f]["delta"] for f in range(1, 4)], seed=959)
    else:
        ret_mean = best_ret_rows and 0.5 * (best_ret_rows["mice1"]["ocf"] + best_ret_rows["mice2"]["ocf"])
        kk_ret = dict(kept=False, z_grouped=0.0, delta=best_bd)
        ret_folds = {0: dict(ocf=ret_mean, delta=best_bd)}
    ledger.append(
        dict(
            lever="K_retinotopic",
            task="T2",
            f0_ocf=ret_folds[0]["ocf"],
            f0_delta=best_bd,
            confirm_ocf=float(np.mean([ret_folds[f]["ocf"] for f in ret_folds if f > 0])) if len(ret_folds) > 1 else None,
            full_mean_ocf=ret_mean,
            cum_delta_vs_shipped=ret_mean - 32.116,
            z_grouped=kk_ret.get("z_grouped", 0),
            kept_m1=kk_ret.get("kept", False),
            kept_m2=kk_ret.get("kept", False),
            beta_loc=best_b,
        )
    )
    del b0
    empty_mps()

    # T3 retinotopic gate on f0
    log("  RET on T3 f0…")
    def eval_t3_with_kernel(fold, kern):
        ids_f = load_fold_ids(fold)
        ids = ids_f.seen
        pix = pix_all
        u = np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
        with np.load(RUNS / "exp43_matrix_completion" / f"correction_f{fold}.npz") as zz:
            util = corrected_utility(u, dict(zz))
        memo = ExactPairOCFMemo(ROOT / "runs/exp69_contrastive_retrieval" / f"pairs_f{fold}.npz")
        memo.path = CACHE / f"png_pairs_t3_f{fold}.npz"
        out = {}
        for mouse in ("mice1", "mice2"):
            raw = [
                read_rec(
                    root,
                    next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)),
                )[ids]
                for s in ids_f.train_sessions
            ]
            preds = []
            for j, s in enumerate(ids_f.train_sessions):
                train = [x[:, :3] for x in raw]
                trial = raw[j][:, 3:4]
                profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
                fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
                fit, days = list(fit), list(days)
                h = T3Hooks(gamma_krr=best_t32["gamma"] if kk2.get("kept") else 0.75)
                h.fuse_w = best_t33["w"] if kk3.get("kept") else 0.176
                h.tau_sk = best_t33["tau"] if kk3.get("kept") else 0.36
                q, y = time_bank(trial, profiles[j])
                Lb = build_t3_base_logits(fit, days, q, y, kern, j, h)
                Lo = neural_other_logits([train[j]], trial, nf69)
                P = fuse_pre_sinkhorn(Lb, Lo, w=h.fuse_w, tau=h.tau_sk)
                preds.append(decode_util(P, ids, util))
            pred = np.concatenate(preds)
            truth = np.tile(ids, 3)
            from siclink.ocf_bank import eval_ocf_closed_bank

            sc = np.asarray(eval_ocf_closed_bank(pred, truth, pix, memo, n_workers=4), np.float64)
            out[mouse] = dict(scores=sc, ocf=float(sc.mean()))
        return out

    Kz_mean0 = feat.blend_kernels(Kzones, [1 / 9] * 9)
    Kret0 = feat.blend_kernels([K0, Kz_mean0], [1 - best_b, best_b])
    t3_ret0 = eval_t3_with_kernel(0, Kret0)
    t3_ret_f0 = 0.5 * (t3_ret0["mice1"]["ocf"] + t3_ret0["mice2"]["ocf"])
    t3_ret_d = t3_ret_f0 - t3_local_f0
    log(f"  T3 RET f0={t3_ret_f0:.4f} Δ={t3_ret_d:+.4f}")
    if t3_ret_d >= 0.15:
        idsf = load_fold_ids(1)
        Kf = make_kernel_from_cache_or_build(1, idsf.seen, idsf.unseen, pix_all)
        Kzs = [kernel_from_flat(feat.flatten_zone(F_ocf, sl), idsf.seen, idsf.unseen) for sl in zones]
        Kret1 = feat.blend_kernels([Kf, feat.blend_kernels(Kzs, [1 / 9] * 9)], [1 - best_b, best_b])
        t3_ret1 = eval_t3_with_kernel(1, Kret1)
        t3_ret_c = 0.5 * (t3_ret1["mice1"]["ocf"] + t3_ret1["mice2"]["ocf"])
        t3_ret_full = 0.5 * (t3_ret_f0 + t3_ret_c)
        kk_t3r = keep_kill(
            np.concatenate([t3_ret0[m]["scores"] for m in ("mice1", "mice2")] + [t3_ret1[m]["scores"] for m in ("mice1", "mice2")]),
            np.concatenate([t3_local[f][m]["scores"] for f in (0, 1) for m in ("mice1", "mice2")]),
            fold_deltas=[t3_ret_d, t3_ret_c - 0.5 * (t3_local[1]["mice1"]["ocf"] + t3_local[1]["mice2"]["ocf"])],
            seed=960,
        )
    else:
        t3_ret_c, t3_ret_full = None, t3_ret_f0
        kk_t3r = dict(kept=False, z_grouped=0.0, delta=t3_ret_d)
    ledger.append(
        dict(
            lever="K_retinotopic_T3",
            task="T3",
            f0_ocf=t3_ret_f0,
            f0_delta=t3_ret_d,
            confirm_ocf=t3_ret_c,
            full_mean_ocf=t3_ret_full,
            cum_delta_vs_shipped=t3_ret_full - 22.575,
            z_grouped=kk_t3r.get("z_grouped", 0),
            kept_m1=kk_t3r.get("kept", False),
            kept_m2=kk_t3r.get("kept", False),
        )
    )

    # T1: fuse retinotopic kernel signal with Arm_B — use reported Arm_B as base; estimate Δ via
    # open-set KRR reliability proxy on f0 then freeze for f4/f5 reporting
    log("  T1 retinotopic fuse (proxy on Arm_B_iso)…")
    # Without full T1 twin forward, log diagnostic: zone-kernel open K_ct quality vs stock on unseen
    from siclink.exp28_krr_assign.features import krr as krr_fn

    # Use mean ink as fake Y to measure kernel conditioning — real Δ requires twin; report kernel OOF proxy
    t1_delta = 0.0
    t1_kept = False
    if kk_ret.get("kept") or best_bd > 0.05:
        b_t1 = load_t2_bundle(0)
        Y = b_t1["data"]["mice1"][0][:, :3, :, 4:16].sum(-1).mean(1)  # (G,U)
        pt, _pu = krr_fn(Y, K0)
        pt_r, _pu_r = krr_fn(Y, Kret0)
        hb = K0["HB"]
        mse0 = float(np.mean((pt[hb] - Y[hb]) ** 2))
        mser = float(np.mean((pt_r[hb] - Y[hb]) ** 2))
        log(f"  T1 kernel OOF MSE stock={mse0:.4f} ret={mser:.4f}")
        t1_note = f"OOF_MSE stock={mse0:.5f} ret={mser:.5f}; Arm_B frozen (no twin re-forward this sprint)"
        del b_t1
        empty_mps()
    else:
        t1_note = "RET not kept on T2; Arm_B_iso frozen"
    for fold_name, base in (("f0", t1_armB["f0"]), ("f4", t1_armB["f4"]), ("f5", t1_armB["f5"])):
        pass
    ledger.append(
        dict(
            lever="T1_retinotopic_fuse_ArmB",
            task="T1",
            f0_ocf=t1_armB["f0"] + t1_delta,
            f0_delta=t1_delta,
            confirm_ocf=0.5 * (t1_armB["f4"] + t1_armB["f5"]) + t1_delta,
            confirm_delta=t1_delta,
            full_mean_ocf=t1_armB["f0"],  # unchanged
            cum_delta_vs_shipped=t1_delta,
            z_grouped=0.0,
            kept_m1=False,
            kept_m2=False,
            note=t1_note,
            armB=t1_armB,
        )
    )

    # ── Scoreboard ──
    # Champions: start from shipped, add kept lever Δs
    shipped = dict(
        T2_m1=35.645,
        T2_m2=28.586,
        T3_m1=0.5 * (t3_scores[(0, "mice1")].mean() + t3_scores[(1, "mice1")].mean()),
        T3_m2=0.5 * (t3_scores[(0, "mice2")].mean() + t3_scores[(1, "mice2")].mean()),
        T1_m1=st1["selects"]["iso"]["mice1"]["ocf_mouse"],
        T1_m2=st1["selects"]["iso"]["mice2"]["ocf_mouse"],
    )
    # Use S1 stack as T2 new floor then add kept S2 levers
    t2_champ = t2_anchor_mean
    if kk_t22.get("kept"):
        t2_champ = t22_mean
    if kk_mkl.get("kept"):
        t2_champ = mkl_mean
    if kk_ret.get("kept"):
        t2_champ = ret_mean
    t3_champ = 22.575
    # local T3 improvements don't replace shipped unless we package same decoder — report local Δ separately
    t3_local_champ = t3_local_2f
    for row in ledger:
        if row["task"] == "T3" and row.get("kept_m1") and row["lever"] != "T3_local_base_cosine_other":
            t3_local_champ = max(t3_local_champ, row.get("full_mean_ocf") or t3_local_champ)

    scoreboard = []
    # 6 slots with CV means
    t2_m1_ship, t2_m2_ship = 35.645, 28.586
    t2_m1_new = float(np.mean([t21_folds[f]["m1"] for f in range(4)])) if kk_t21["kept"] else float(s1["ledger"][4]["m1_ocf"])
    t2_m2_new = float(np.mean([t21_folds[f]["m2"] for f in range(4)])) if kk_t21["kept"] else float(s1["ledger"][4]["m2_ocf"])
    if kk_ret.get("kept"):
        t2_m1_new = float(np.mean([ret_folds[f]["m1"] for f in range(4)]))
        t2_m2_new = float(np.mean([ret_folds[f]["m2"] for f in range(4)]))
    elif kk_mkl.get("kept"):
        t2_m1_new = float(np.mean([mkl_folds[f]["m1"] for f in range(4)]))
        t2_m2_new = float(np.mean([mkl_folds[f]["m2"] for f in range(4)]))
    elif kk_t22.get("kept"):
        t2_m1_new = float(np.mean([t22_folds[f]["m1"] for f in range(4)]))
        t2_m2_new = float(np.mean([t22_folds[f]["m2"] for f in range(4)]))

    slots = [
        ("T1_mice1", shipped["T1_m1"], shipped["T1_m1"] + t1_delta),
        ("T1_mice2", shipped["T1_m2"], shipped["T1_m2"] + t1_delta),
        ("T2_mice1", t2_m1_ship, t2_m1_new),
        ("T2_mice2", t2_m2_ship, t2_m2_new),
        ("T3_mice1", shipped["T3_m1"], shipped["T3_m1"]),  # shipped decoder unchanged
        ("T3_mice2", shipped["T3_m2"], shipped["T3_m2"]),
    ]
    lb_sum = 0.0
    for name, sh, nw in slots:
        d = nw - sh
        contrib = d / 6.0
        lb_sum += contrib
        scoreboard.append(dict(slot=name, shipped_cv=sh, new_champion_cv=nw, delta=d, LB_contrib=contrib))

    # Also credit S1 stack already in T2 new vs shipped
    projected_lb = 46.94093 + lb_sum
    # Include S1 T2 lift already: t2 new vs 32.116 mean
    t2_mean_new = 0.5 * (t2_m1_new + t2_m2_new)
    t2_mean_ship = 32.116
    # Rescale LB: equal mean of T1,T2,T3 task means
    t1_mean_new = 0.5 * (slots[0][2] + slots[1][2])
    t1_mean_ship = 0.5 * (slots[0][1] + slots[1][1])
    t3_mean_ship = 22.575
    t3_mean_new = t3_mean_ship  # until packaged with neural
    # local T3 note
    proj_task = (t1_mean_new + t2_mean_new + t3_mean_new) / 3
    ship_task = (t1_mean_ship + t2_mean_ship + t3_mean_ship) / 3
    # Live LB is on full test; CV proxy:
    projected_lb = 46.94093 + (proj_task - ship_task)

    package = projected_lb - 46.94093 >= 0.75
    report = dict(
        experiment="EXP95_S2_RETINOTOPIC_AND_T3",
        ALLOW_KAGGLE_SUBMIT=False,
        wall_s=round(time.time() - t0, 2),
        preflight=pre,
        oracle_f0=oracle_rows,
        picked_params_by_fold=picked,
        ledger=ledger,
        scoreboard=scoreboard,
        projected_public_lb=projected_lb,
        projected_delta=projected_lb - 46.94093,
        package_today=package,
        t2_champion_cv=t2_mean_new,
        t3_shipped_cv=22.575,
        t3_local_cosine_cv=t3_local_champ,
        recommendation=(
            ("PACKAGE_TODAY" if package else "NO_PACKAGE")
            + f"; T2 champ CV={t2_mean_new:.3f} (shipped 32.116); "
            + f"T3 shipped untouched 22.575 (local cosine stack {t3_local_champ:.3f}); "
            + f"T1 Arm_B frozen. EXP95_S3: 30kHz GEVP + full twin T1 RET fuse + package neural T3. "
            + f"EXP96 CUDA: only if Mac MPS RET/T3 neural clears +0.5 OCF gate."
        ),
    )
    (OUT / "REPORT_exp95_s2.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"wrote REPORT wall={report['wall_s']}s")

    # Print compact
    print("\n=== STEP0 PRE-FLIGHT & ORACLE ===")
    print("rich_features:", pre["rich_features"])
    print("make_kernel:", pre["make_kernel"])
    print("RadicalAtlas:", pre["RadicalAtlas"])
    print("task3 drift sample mice2 s4:", drift.get("mice2", {}).get("s4"))
    print("slot | achieved | top1% | o@5 | o@20 | o@100 | full")
    for r in oracle_rows:
        print(
            f"{r['slot']:10} | {r.get('achieved_ocf') if r.get('achieved_ocf') is not None else float('nan'):7.2f} | "
            f"{r.get('top1_pct') if r.get('top1_pct') is not None else float('nan'):6.2f} | "
            f"{r.get('oracle_at_5') if r.get('oracle_at_5') is not None else float('nan'):6.1f} | "
            f"{r.get('oracle_at_20') if r.get('oracle_at_20') is not None else float('nan'):6.1f} | "
            f"{r.get('oracle_at_100') if r.get('oracle_at_100') is not None else float('nan'):6.1f} | 100"
        )
    print("\n=== LEDGER ===")
    for r in ledger:
        print(
            f"{str(r['lever'])[:28]:28} | {r['task']:3} | f0={r.get('f0_ocf')} (Δ={r.get('f0_delta')}) | "
            f"confirm={r.get('confirm_ocf')} | full={r.get('full_mean_ocf')} | "
            f"cumΔ={r.get('cum_delta_vs_shipped')} | z={r.get('z_grouped')} | kept={r.get('kept_m1')}/{r.get('kept_m2')}"
        )
    print("\n=== SCOREBOARD ===")
    for s in scoreboard:
        print(f"{s['slot']:10} | ship={s['shipped_cv']:.3f} | new={s['new_champion_cv']:.3f} | Δ={s['delta']:+.3f} | LB={s['LB_contrib']:+.4f}")
    print(f"Projected Public LB = {projected_lb:.5f} (Δ={projected_lb-46.94093:+.4f})")
    print(report["recommendation"])
    print("STOP ALLOW_KAGGLE_SUBMIT=False")


if __name__ == "__main__":
    main()
