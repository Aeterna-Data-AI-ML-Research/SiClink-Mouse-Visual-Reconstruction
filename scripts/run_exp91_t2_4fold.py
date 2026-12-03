#!/usr/bin/env python3
"""EXP91 — 4-fold confirm dead_p + day-affinity in exp76; public session5 audit. Local CPU."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import numpy as np
import torch

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False
torch.set_num_threads(4)

REPO = find_repo_root()
OUT = REPO / "runs" / "exp91_t2_4fold"
CACHE = REPO / ".cache_tmp" / "exp91_t2_4fold"
EXP90_CACHE = REPO / ".cache_tmp" / "exp90_t2_crack"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

TAG_TRANS = "TRANSDUCTIVE"
SESSION_DAY = {"session1": 1, "session2": 2, "session3": 3, "session4": 4, "session5": 5}
FOLD_HELD = {0: "session4", 1: "session3", 2: "session2", 3: "session1"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|exp91] {msg}", flush=True)


def save(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float))
    log(f"wrote {OUT / name}")


# ── features / decode (parity with exp90) ────────────────────
def neural_features(raw: np.ndarray, unit_w: np.ndarray | None = None) -> np.ndarray:
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)
    if unit_w is not None:
        counts = counts * unit_w[None, None, :, None]
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def metrics_L(L, truth=None):
    n = L.shape[0]
    truth = np.arange(n) if truth is None else truth
    order = np.argsort(-L, 1)
    return {
        "top1": float((order[:, 0] == truth).mean()),
        "r_at_100": float((order[:, :100] == truth[:, None]).any(1).mean()),
    }


def decode_png(L, ids, pix, util, memo, temp=0.2):
    from scripts.exp32_expected_ocf import posterior
    from scripts.exp74_t2 import eval_ocf_closed_bank

    P = posterior(L.astype(np.float32), temp)
    local = (P @ util.T).argmax(1)
    pred = ids[local]
    m = metrics_L(L)
    sc = eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=6)
    return {**m, "ocf": float(np.mean(sc)), "scores": np.asarray(sc, np.float64), "pred_local": local}


def paired_z(a, b, seed=91):
    from scripts.exp74_t2 import paired_sample_bootstrap_z

    return paired_sample_bootstrap_z(np.asarray(a, np.float64), np.asarray(b, np.float64), seed=seed)


def split_half_reliability(raw: np.ndarray) -> np.ndarray:
    """2-vs-2 r_split(u) on day; shape (U,). TRANSDUCTIVE unlabeled."""
    a = raw[:, :2].mean(1)
    b = raw[:, 2:].mean(1)
    U = a.shape[1]
    r = np.zeros(U)
    for u in range(U):
        xa = a[:, u].reshape(len(a), -1).ravel()
        xb = b[:, u].reshape(len(b), -1).ravel()
        if xa.std() < 1e-8 or xb.std() < 1e-8:
            r[u] = 0.0
        else:
            r[u] = float(np.corrcoef(xa, xb)[0, 1])
    return np.nan_to_num(r, nan=0.0)


def unit_profile(raw: np.ndarray) -> dict:
    """Unlabeled per-unit mean log-rate, std, r_split."""
    # raw N,R,U,T
    rates = raw.mean((0, 1, 3)).astype(np.float64)  # U
    stds = raw.std((0, 1, 3)).astype(np.float64)
    log_rate = np.log1p(np.maximum(rates, 0.0))
    return {
        "log_rate": log_rate,
        "std": stds,
        "r_split": split_half_reliability(raw),
    }


def corr_safe(a, b) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def unsup_day_sim(prof_t: dict, prof_s: dict) -> float:
    """Mean of unlabeled profile correlations (log_rate, std, r_split)."""
    keys = ("log_rate", "std", "r_split")
    return float(np.mean([corr_safe(prof_t[k], prof_s[k]) for k in keys]))


def softmax(x, T):
    x = np.asarray(x, np.float64) / max(T, 1e-6)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


# ── fold bundle / L76 ────────────────────────────────────────
def load_bundle(fold: int):
    from scripts.exp74_t2 import (
        RUNS,
        make_fold_splits,
        prepare_stimuli,
        read_recording,
        ExactPairOCFMemo,
    )

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    sp = make_fold_splits(img, seed=0)[fold]
    ids = sp.seen_targets
    assert len(ids) == 2408
    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    util = np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
    memo_path = REPO / "runs/exp76_supervised_match" / f"t2_pairs{fold}.npz"
    if not memo_path.exists():
        memo_path = RUNS / "exp74_repeat_evidence" / f"pairs{fold}.npz"
    memo = ExactPairOCFMemo(memo_path)
    memo.path = CACHE / f"png_pairs_f{fold}.npz"
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    data = {}
    for mouse in ("mice1", "mice2"):
        raw = [
            read_recording(
                root,
                next(
                    e
                    for e in entries
                    if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)
                ),
            )[0][ids]
            for s in [*sp.train_sessions, sp.heldout_session]
        ]
        data[mouse] = raw
    return {
        "fold": fold,
        "ids": ids,
        "pix": pix,
        "util": np.asarray(util),
        "kernel": kernel,
        "memo": memo,
        "sp": sp,
        "data": data,
        "root": root,
        "train_sessions": list(sp.train_sessions),
        "heldout_session": sp.heldout_session,
    }


def _locked_and_neural(bundle, mouse, unit_w, day_w, net, stats):
    from scripts.exp74_t2 import (
        time_bank,
        time_components,
        view,
        score_time,
        add_evidence,
        corrected_counts,
    )
    from scripts.exp76_match import embed

    raws = bundle["data"][mouse]
    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]
    if day_w is None:
        day_w = np.ones(3, np.float64) / 3.0
    else:
        day_w = np.asarray(day_w, np.float64)
        day_w = day_w / day_w.sum()

    def weight_raw(x):
        if unit_w is None:
            return x
        return x * unit_w[None, None, :, None]

    train_w = [weight_raw(x) for x in train]
    trial_w = weight_raw(trial)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train_w]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(train_w, profiles)))
    q, y = time_bank(trial_w, np.average(profiles, axis=0, weights=day_w))
    days_s = [d * float(day_w[i]) for i, d in enumerate(days)]
    l = add_evidence(
        view(list(fit), corrected_counts(list(fit), q, "locked"), bundle["kernel"], None)[2],
        score_time(days_s, time_components(days_s, "t2"), y, bundle["kernel"], None),
        0.75,
    )
    sources = [neural_features(x, unit_w) for x in train]
    if unit_w is None and stats is not None:
        st = stats
    else:
        st = []
        for s in sources:
            mu = s.mean((0, 1))
            sd = np.maximum(s.std((0, 1)), 0.12)
            st.append((mu, sd))
    gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, st)], 0)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
    x = neural_features(trial, unit_w)
    query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
    neural = query @ gallery.T
    L_match = add_evidence(l, neural, 0.15)
    return l.astype(np.float32), L_match.astype(np.float32)


def _seed(fold, mouse):
    return 760 + fold * 2 + (0 if mouse == "mice1" else 1)


def train_or_load_matcher(bundle, mouse: str):
    from scripts.exp76_match import train_matcher

    fold = bundle["fold"]
    path = CACHE / f"matcher_{mouse}_f{fold}.pt"
    # reuse exp90 matchers for f0/f1
    if not path.exists() and fold in (0, 1):
        src = EXP90_CACHE / f"matcher_{mouse}_f{fold}.pt"
        if src.exists():
            path.write_bytes(src.read_bytes())
            log(f"copied matcher {mouse} f{fold} from exp90")
    train = [x[:, :3] for x in bundle["data"][mouse][:3]]
    sources = [neural_features(x) for x in train]
    pictures = bundle["pix"][bundle["ids"]]
    if path.exists():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        net = blob["net"]
        stats = blob["stats"]
        net.eval()
        log(f"matcher cache hit {mouse} f{fold}")
        return net, stats
    log(f"train_matcher {mouse} f{fold}…")
    net, stats = train_matcher(sources, pictures, _seed(fold, mouse))
    torch.save({"net": net, "stats": stats, "seed": _seed(fold, mouse)}, path)
    return net, stats


def compute_L76(bundle, mouse, unit_w=None, day_w=None, net=None, stats=None):
    if net is None or stats is None:
        net, stats = train_or_load_matcher(bundle, mouse)
    return _locked_and_neural(bundle, mouse, unit_w, day_w, net, stats)


def get_L76_base(bundle, mouse):
    path = CACHE / f"L76_{mouse}_f{bundle['fold']}.npz"
    if not path.exists() and bundle["fold"] in (0, 1):
        src = EXP90_CACHE / f"L76_{mouse}_f{bundle['fold']}.npz"
        if src.exists():
            path.write_bytes(src.read_bytes())
            log(f"copied L76 {mouse} f{bundle['fold']} from exp90")
    net, stats = train_or_load_matcher(bundle, mouse)
    if path.exists():
        z = np.load(path)
        log(f"L76 cache hit {mouse} f{bundle['fold']}")
        return z["L_locked"], z["L_match"], net, stats
    log(f"computing L76 base {mouse} f{bundle['fold']}…")
    L_locked, L_match = compute_L76(bundle, mouse, net=net, stats=stats)
    np.savez_compressed(path, L_locked=L_locked, L_match=L_match)
    return L_locked, L_match, net, stats


# ── Step 1: public session5 audit ────────────────────────────
def step1_session5_audit() -> dict:
    from scripts.exp74_t2 import read_recording

    log("STEP1 public session5 dead-unit / day-similarity audit…")
    root = load_paths().official
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    sessions = ["session1", "session2", "session3", "session4", "session5"]
    table = []
    profiles = {}
    for mouse in ("mice1", "mice2"):
        profiles[mouse] = {}
        for sess in sessions:
            if sess == "session5":
                entry = next(
                    e
                    for e in entries
                    if e["split"] == "test"
                    and e.get("task") == "task2"
                    and e["mouse"] == mouse
                    and e["session"] == "session5"
                )
            else:
                entry = next(
                    e
                    for e in entries
                    if e["split"] == "train" and e["mouse"] == mouse and e["session"] == sess
                )
            raw, _ = read_recording(root, entry)
            # task2: 2748 × 4
            assert raw.shape[0] >= 2748 and raw.shape[1] == 4, (mouse, sess, raw.shape)
            raw = raw[:2748]
            prof = unit_profile(raw)
            profiles[mouse][sess] = prof
            r = prof["r_split"]
            row = {
                "mouse": mouse,
                "session": sess,
                "med_rsplit": float(np.median(r)),
                "p10_rsplit": float(np.percentile(r, 10)),
                "n_lt_0.05": int((r < 0.05).sum()),
                "n_lt_0": int((r < 0.0).sum()),
                "n_units": int(len(r)),
                "tag": TAG_TRANS if sess == "session5" else "TRAIN_LABELED_DAY_BUT_RS_UNLABELED",
            }
            table.append(row)
            log(
                f"  {mouse} {sess}: med={row['med_rsplit']:.3f} p10={row['p10_rsplit']:.3f} "
                f"n<0.05={row['n_lt_0.05']} n<0={row['n_lt_0']}"
            )

    # nearest source day (unsup) for each target incl session5
    for mouse in ("mice1", "mice2"):
        sources = ["session1", "session2", "session3", "session4"]
        for tgt in sessions:
            sims = {s: unsup_day_sim(profiles[mouse][tgt], profiles[mouse][s]) for s in sources if s != tgt}
            # for train targets, exclude self; for s5 all sources
            if tgt in sources:
                sims = {s: unsup_day_sim(profiles[mouse][tgt], profiles[mouse][s]) for s in sources if s != tgt}
            else:
                sims = {s: unsup_day_sim(profiles[mouse][tgt], profiles[mouse][s]) for s in sources}
            nearest = max(sims, key=sims.get)
            for row in table:
                if row["mouse"] == mouse and row["session"] == tgt:
                    row["nearest_source_day_unsup"] = nearest
                    row["unsup_sims"] = {k: float(v) for k, v in sims.items()}
                    # chrono nearest among sources
                    td = SESSION_DAY[tgt]
                    chrono = min(sources if tgt not in sources else [s for s in sources if s != tgt],
                                 key=lambda s: abs(SESSION_DAY[s] - td))
                    row["nearest_source_day_chrono"] = chrono

    # cross-day similarity matrix (for report)
    sim_mats = {}
    for mouse in ("mice1", "mice2"):
        mat = {}
        for a in sessions:
            for b in sessions:
                if a >= b:
                    continue
                mat[f"{a}_vs_{b}"] = unsup_day_sim(profiles[mouse][a], profiles[mouse][b])
        sim_mats[mouse] = mat
        log(f"  {mouse} unsup sims: " + ", ".join(f"{k}={v:.3f}" for k, v in mat.items()))

    out = {"table": table, "sim_mats": sim_mats, "tag": TAG_TRANS}
    save("step1_session5_audit.json", out)
    return out


# ── day weights ──────────────────────────────────────────────
def day_weights_for_bundle(bundle, mouse, mode: str, T_day: float = 1.0):
    """Return (day_w[3], meta). Modes: equal | chrono | profile."""
    train_sess = bundle["train_sessions"]
    held = bundle["heldout_session"]
    td = SESSION_DAY[held]
    if mode == "equal":
        return np.ones(3) / 3.0, {"mode": mode}
    if mode == "chrono":
        sims = np.array([np.exp(-abs(td - SESSION_DAY[s]) / 1.5) for s in train_sess], np.float64)
        w = sims / sims.sum()  # pure decay, also report softmax variant
        w_sm = softmax(sims, T_day)  # sims already positive decay — use log-space via soft on log?
        # user asked: softmax(sim/T) with sim = exp(-|d|/1.5) OR separately log chrono decay
        # Use normalized exp decay as primary chrono; also store softmax of raw -|d|
        dists = np.array([-abs(td - SESSION_DAY[s]) for s in train_sess], np.float64)
        w = softmax(dists, T_day)  # equiv to soft over chrono affinity
        return w, {"mode": mode, "T_day": T_day, "dists": dists.tolist(), "w": w.tolist(), "tag": TAG_TRANS}
    if mode == "profile":
        raws = bundle["data"][mouse]
        # raws order = train_sessions + held
        prof_t = unit_profile(raws[3])
        sims = []
        for i in range(3):
            prof_s = unit_profile(raws[i])
            sims.append(unsup_day_sim(prof_t, prof_s))
        sims = np.asarray(sims, np.float64)
        w = softmax(sims, T_day)
        return w, {"mode": mode, "T_day": T_day, "sims": sims.tolist(), "w": w.tolist(), "tag": TAG_TRANS}
    raise ValueError(mode)


def unit_w_dead(r_target, p, r_source=None, joint=False):
    if joint:
        assert r_source is not None
        w = (np.clip(r_target, 0, 1) * np.clip(r_source, 0, 1)) ** 0.25
        # note: joint uses fixed **0.25 regardless of p label; p in name is dead_joint_p0.50
        return w
    return np.clip(r_target, 0, 1) ** p


def source_rsplit_mean(raws_train):
    """Mean r_split across 3 source days (unlabeled)."""
    rs = [split_half_reliability(x) for x in raws_train]
    return np.mean(rs, 0)


# ── Step 2: 4-fold arms ──────────────────────────────────────
def eval_arm(bundle, mouse, net, stats, unit_w, day_w, util=None):
    util = bundle["util"] if util is None else util
    _, L = compute_L76(bundle, mouse, unit_w=unit_w, day_w=day_w, net=net, stats=stats)
    return decode_png(L, bundle["ids"], bundle["pix"], util, bundle["memo"])


def step2_fourfold(audit) -> dict:
    log("STEP2 4-fold Task2 inside exp76…")
    published = {}
    for f in range(4):
        published[f] = json.loads((REPO / "runs/exp76_supervised_match" / f"t2_f{f}.json").read_text())
    pub_mean = float(np.mean([published[f]["ocf"] for f in range(4)]))
    log(f"published exp76 4-fold mean={pub_mean:.6f} (expect ~32.116)")

    bundles = {}
    for f in range(4):
        log(f"load bundle fold {f} held={FOLD_HELD[f]}…")
        bundles[f] = load_bundle(f)

    # baselines + assert
    base = {}  # (fold, mouse) -> dict with scores, ocf, top1, r100, net, stats, r_split
    base_fold_ocf = []
    for f in range(4):
        fold_scores = []
        for mouse in ("mice1", "mice2"):
            _, L76, net, stats = get_L76_base(bundles[f], mouse)
            m = decode_png(L76, bundles[f]["ids"], bundles[f]["pix"], bundles[f]["util"], bundles[f]["memo"])
            r_tgt = split_half_reliability(bundles[f]["data"][mouse][3])
            r_src = source_rsplit_mean(bundles[f]["data"][mouse][:3])
            np.save(CACHE / f"rsplit_{mouse}_f{f}.npy", r_tgt)
            base[(f, mouse)] = {
                "scores": m["scores"],
                "ocf": m["ocf"],
                "top1": m["top1"],
                "r_at_100": m["r_at_100"],
                "net": net,
                "stats": stats,
                "r_tgt": r_tgt,
                "r_src": r_src,
                "L76": L76,
            }
            fold_scores.append(m["scores"])
            log(f"  base f{f} {mouse}: ocf={m['ocf']:.4f} top1={m['top1']:.4f} r100={m['r_at_100']:.4f}")
        # equal-mean of two mice (same as exp76 fold ocf)
        focf = float(np.mean([base[(f, "mice1")]["ocf"], base[(f, "mice2")]["ocf"]]))
        base_fold_ocf.append(focf)
        err = abs(focf - published[f]["ocf"])
        log(f"  base f{f} mean={focf:.6f} published={published[f]['ocf']:.6f} |err|={err:.3e}")
        assert err < 1e-3, f"parity fail fold {f}: {focf} vs {published[f]['ocf']}"
    mean4 = float(np.mean(base_fold_ocf))
    log(f"HARD ASSERT ok: mean4={mean4:.6f} vs {pub_mean:.6f} |err|={abs(mean4-pub_mean):.3e}")
    assert abs(mean4 - pub_mean) < 1e-3

    # Precompute day weights (profile + chrono) for each (fold, mouse) at a few T
    T_GRID = [0.5, 1.0, 2.0]
    day_meta = {}
    for f in range(4):
        for mouse in ("mice1", "mice2"):
            for T in T_GRID:
                w_p, meta_p = day_weights_for_bundle(bundles[f], mouse, "profile", T)
                w_c, meta_c = day_weights_for_bundle(bundles[f], mouse, "chrono", T)
                day_meta[(f, mouse, "profile", T)] = (w_p, meta_p)
                day_meta[(f, mouse, "chrono", T)] = (w_c, meta_c)
            # also T=1 defaults
            log(
                f"  day_w f{f} {mouse} profile@1 sims={day_meta[(f,mouse,'profile',1.0)][1]['sims']} "
                f"w={day_meta[(f,mouse,'profile',1.0)][0].round(3).tolist()} "
                f"chrono_w={day_meta[(f,mouse,'chrono',1.0)][0].round(3).tolist()}"
            )

    # Fixed arms (no LODO)
    fixed_arms = [
        ("exp76_base", dict(kind="base")),
        ("dead_p0.25", dict(kind="dead", p=0.25, joint=False)),
        ("dead_p0.50", dict(kind="dead", p=0.50, joint=False)),
        ("dead_joint_p0.50", dict(kind="dead", p=0.50, joint=True)),
        ("day_prox_auto", dict(kind="day", mode="profile", T=1.0)),
        ("day_chrono", dict(kind="day", mode="chrono", T=1.0)),  # logged separately
    ]

    # Storage: arm -> fold -> mouse -> metrics
    results = {a[0]: {} for a in fixed_arms}
    results["combo_dead_plus_day"] = {}

    def run_cfg(f, mouse, cfg):
        b = base[(f, mouse)]
        net, stats = b["net"], b["stats"]
        if cfg["kind"] == "base":
            return {
                "ocf": b["ocf"],
                "top1": b["top1"],
                "r_at_100": b["r_at_100"],
                "scores": b["scores"],
            }
        unit_w = None
        day_w = None
        if cfg["kind"] == "dead":
            unit_w = unit_w_dead(b["r_tgt"], cfg["p"], b["r_src"], joint=cfg["joint"])
        elif cfg["kind"] == "day":
            day_w = day_meta[(f, mouse, cfg["mode"], cfg["T"])][0]
        elif cfg["kind"] == "combo":
            unit_w = unit_w_dead(b["r_tgt"], cfg["p"], b["r_src"], joint=False)
            day_w = day_meta[(f, mouse, "profile", cfg["T"])][0]
        else:
            raise ValueError(cfg)
        m = eval_arm(bundles[f], mouse, net, stats, unit_w, day_w)
        return m

    # Evaluate fixed arms
    for arm_name, cfg in fixed_arms:
        log(f"ARM {arm_name}…")
        for f in range(4):
            results[arm_name][f] = {}
            for mouse in ("mice1", "mice2"):
                m = run_cfg(f, mouse, cfg)
                results[arm_name][f][mouse] = m
                d = m["ocf"] - base[(f, mouse)]["ocf"]
                log(f"  {arm_name} f{f} {mouse}: ocf={m['ocf']:.4f} Δ={d:+.4f}")

    # combo via inner 3-fold LODO: pick (p, T) maximizing mean Δ on 3 train folds
    P_GRID = [0.25, 0.50]
    log("ARM combo_dead_plus_day via 3-fold LODO…")
    # Precompute all (p,T) OCF for all folds (needed for LODO + final)
    combo_cache = {}  # (f, mouse, p, T) -> metrics
    for p in P_GRID:
        for T in T_GRID:
            for f in range(4):
                for mouse in ("mice1", "mice2"):
                    key = (f, mouse, p, T)
                    log(f"  precompute combo p={p} T={T} f{f} {mouse}…")
                    combo_cache[key] = run_cfg(f, mouse, dict(kind="combo", p=p, T=T))

    combo_picks = {}
    for f_out in range(4):
        train_folds = [f for f in range(4) if f != f_out]
        best = None
        best_score = -1e9
        for p in P_GRID:
            for T in T_GRID:
                deltas = []
                for f in train_folds:
                    for mouse in ("mice1", "mice2"):
                        deltas.append(combo_cache[(f, mouse, p, T)]["ocf"] - base[(f, mouse)]["ocf"])
                score = float(np.mean(deltas))
                if score > best_score:
                    best_score = score
                    best = (p, T, score)
        p_star, T_star, _ = best
        combo_picks[f_out] = {"p": p_star, "T_day": T_star, "inner_mean_delta": best_score, "tag": TAG_TRANS}
        results["combo_dead_plus_day"][f_out] = {}
        for mouse in ("mice1", "mice2"):
            m = combo_cache[(f_out, mouse, p_star, T_star)]
            results["combo_dead_plus_day"][f_out][mouse] = m
            d = m["ocf"] - base[(f_out, mouse)]["ocf"]
            log(f"  combo f{f_out} pick p={p_star} T={T_star}: {mouse} ocf={m['ocf']:.4f} Δ={d:+.4f}")

    # Bonus: exp43 utility on Fold-0
    log("BONUS exp43 utility on Fold-0…")
    from scripts.exp69_contrastive_retrieval import corrected_utility, RUNS

    u0 = np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy")
    with np.load(RUNS / "exp43_matrix_completion" / "correction_f0.npz") as z:
        util43 = np.asarray(corrected_utility(u0, dict(z)), np.float32)
    util_bonus = {}
    for mouse in ("mice1", "mice2"):
        L76 = base[(0, mouse)]["L76"]
        m43 = decode_png(L76, bundles[0]["ids"], bundles[0]["pix"], util43, bundles[0]["memo"])
        d = m43["ocf"] - base[(0, mouse)]["ocf"]
        util_bonus[mouse] = {"ocf": m43["ocf"], "delta": d, "top1": m43["top1"], "r_at_100": m43["r_at_100"]}
        log(f"  util43 f0 {mouse}: ocf={m43['ocf']:.4f} Δ={d:+.4f}")
    util_bonus["mean_delta"] = float(np.mean([util_bonus["mice1"]["delta"], util_bonus["mice2"]["delta"]]))

    # Aggregate tables
    arm_names = [a[0] for a in fixed_arms] + ["combo_dead_plus_day"]
    table = []
    for arm in arm_names:
        fold_means = []
        fold_deltas = []
        m1_ocfs, m2_ocfs = [], []
        all_sc_arm, all_sc_base = [], []
        r100_arm, r100_base = [], []
        top1_arm, top1_base = [], []
        for f in range(4):
            m1 = results[arm][f]["mice1"]
            m2 = results[arm][f]["mice2"]
            focf = 0.5 * (m1["ocf"] + m2["ocf"])
            b1, b2 = base[(f, "mice1")], base[(f, "mice2")]
            bmean = 0.5 * (b1["ocf"] + b2["ocf"])
            fold_means.append(focf)
            fold_deltas.append(focf - bmean)
            m1_ocfs.append(m1["ocf"])
            m2_ocfs.append(m2["ocf"])
            # glyph scores: average mice (same glyph ids)
            all_sc_arm.append(0.5 * (m1["scores"] + m2["scores"]))
            all_sc_base.append(0.5 * (b1["scores"] + b2["scores"]))
            r100_arm.append(0.5 * (m1["r_at_100"] + m2["r_at_100"]))
            r100_base.append(0.5 * (b1["r_at_100"] + b2["r_at_100"]))
            top1_arm.append(0.5 * (m1["top1"] + m2["top1"]))
            top1_base.append(0.5 * (b1["top1"] + b2["top1"]))
        sc_a = np.concatenate(all_sc_arm)
        sc_b = np.concatenate(all_sc_base)
        pz = paired_z(sc_a, sc_b, seed=9100)
        row = {
            "arm": arm,
            "tag": TAG_TRANS if arm != "exp76_base" else "LOCKED_BASELINE",
            "f0_s4": fold_means[0],
            "f1_s3": fold_means[1],
            "f2_s2": fold_means[2],
            "f3_s1": fold_means[3],
            "mean_4f": float(np.mean(fold_means)),
            "m1_4f": float(np.mean(m1_ocfs)),
            "m2_4f": float(np.mean(m2_ocfs)),
            "delta_4f": float(np.mean(fold_means) - mean4),
            "z_glyph_4f": float(pz["z"]),
            "worst_day_delta": float(np.min(fold_deltas)),
            "n_folds_positive": int(sum(d > 0 for d in fold_deltas)),
            "fold_deltas": [float(d) for d in fold_deltas],
            "top1_delta": float(np.mean(top1_arm) - np.mean(top1_base)),
            "R_at_100_delta": float(np.mean(r100_arm) - np.mean(r100_base)),
            "fold_ocfs": [float(x) for x in fold_means],
        }
        if arm == "combo_dead_plus_day":
            row["lodo_picks"] = combo_picks
        table.append(row)
        log(
            f"SUMMARY {arm}: mean4={row['mean_4f']:.4f} Δ={row['delta_4f']:+.4f} "
            f"z={row['z_glyph_4f']:.2f} worstΔ={row['worst_day_delta']:+.4f} "
            f"pos={row['n_folds_positive']}/4 R@100Δ={row['R_at_100_delta']:+.4f}"
        )

    out = {
        "published_mean4": pub_mean,
        "recomputed_base_mean4": mean4,
        "parity_ok": True,
        "table": table,
        "combo_picks": combo_picks,
        "util43_bonus_f0": util_bonus,
        "day_meta_sample": {
            f"{f}_{mouse}_{mode}_T{T}": day_meta[(f, mouse, mode, T)][1]
            for f in range(4)
            for mouse in ("mice1",)
            for mode in ("profile", "chrono")
            for T in (1.0,)
        },
    }
    # strip scores from nested results for JSON (keep ocf metrics only)
    slim = {}
    for arm in arm_names:
        slim[arm] = {}
        for f in range(4):
            slim[arm][str(f)] = {
                mouse: {
                    "ocf": float(results[arm][f][mouse]["ocf"]),
                    "top1": float(results[arm][f][mouse]["top1"]),
                    "r_at_100": float(results[arm][f][mouse]["r_at_100"]),
                    "delta": float(results[arm][f][mouse]["ocf"] - base[(f, mouse)]["ocf"]),
                }
                for mouse in ("mice1", "mice2")
            }
    out["per_fold_mouse"] = slim
    save("step2_fourfold.json", out)
    return out, table, util_bonus, mean4


def gate_verdict(table, audit) -> dict:
    # Prefer combo if best; else best dead/day among promotion candidates
    cands = [r for r in table if r["arm"] != "exp76_base"]
    best = max(cands, key=lambda r: (r["delta_4f"], r["z_glyph_4f"]))
    # session5 shows dead/drifted units?
    s5 = [r for r in audit["table"] if r["session"] == "session5"]
    # compare med_rsplit to session3 (clean) and session4 (drifted)
    deadish = False
    for mouse in ("mice1", "mice2"):
        bys = {r["session"]: r for r in audit["table"] if r["mouse"] == mouse}
        # dead if s5 has elevated n_lt_0.05 vs s3, or med closer to s4 than s3
        if bys["session5"]["n_lt_0.05"] >= bys["session3"]["n_lt_0.05"]:
            deadish = True
        if bys["session5"]["med_rsplit"] <= bys["session3"]["med_rsplit"] + 0.02:
            # not cleaner than s3
            if bys["session5"]["n_lt_0.05"] > 0 or bys["session5"]["n_lt_0"] > 0:
                deadish = True
    promote = (
        best["delta_4f"] >= 0.80
        and best["z_glyph_4f"] >= 3.5
        and best["n_folds_positive"] >= 3
        and best["worst_day_delta"] >= -0.25
        and deadish
    )
    return {
        "verdict": "PROMOTE_T2_READY" if promote else "SMALL_OR_KILL",
        "best_arm": best["arm"],
        "best_delta_4f": best["delta_4f"],
        "best_z_glyph_4f": best["z_glyph_4f"],
        "best_worst_day_delta": best["worst_day_delta"],
        "best_n_folds_positive": best["n_folds_positive"],
        "session5_dead_or_drifted": deadish,
        "promote_checks": {
            "delta_ge_0.80": best["delta_4f"] >= 0.80,
            "z_ge_3.5": best["z_glyph_4f"] >= 3.5,
            "folds_pos_ge_3": best["n_folds_positive"] >= 3,
            "worst_day_ge_-0.25": best["worst_day_delta"] >= -0.25,
            "session5_deadish": deadish,
        },
        "ALLOW_KAGGLE_SUBMIT": False,
        "next": "GPU EXP92 deep T2/T3 neural sprint" if not promote else "Bank T2 dead_p/day upgrade then EXP92",
    }


def print_report(audit, table, util_bonus, gate):
    print("\n" + "=" * 88)
    print("EXP91 REPORT — Public session5 vs session1..4 Dead-Unit Audit")
    print("=" * 88)
    print(
        f"{'mouse':6} {'session':9} {'med_rsplit':>10} {'p10_rsplit':>10} "
        f"{'n_lt_0.05':>9} {'n_lt_0':>6} {'nearest_source_day_unsup':>24}"
    )
    for r in audit["table"]:
        print(
            f"{r['mouse']:6} {r['session']:9} {r['med_rsplit']:10.4f} {r['p10_rsplit']:10.4f} "
            f"{r['n_lt_0.05']:9d} {r['n_lt_0']:6d} {r.get('nearest_source_day_unsup','?'):>24}"
        )

    print("\n" + "=" * 88)
    print("EXP91 REPORT — 4-Fold Exact PNG OCF")
    print("=" * 88)
    hdr = (
        f"{'arm':22} {'f0_s4':>7} {'f1_s3':>7} {'f2_s2':>7} {'f3_s1':>7} "
        f"{'mean_4f':>7} {'m1_4f':>7} {'m2_4f':>7} {'delta_4f':>8} {'z_glyph_4f':>10} "
        f"{'worst_day_Δ':>11} {'R@100_Δ':>8}"
    )
    print(hdr)
    for r in table:
        print(
            f"{r['arm']:22} {r['f0_s4']:7.3f} {r['f1_s3']:7.3f} {r['f2_s2']:7.3f} {r['f3_s1']:7.3f} "
            f"{r['mean_4f']:7.3f} {r['m1_4f']:7.3f} {r['m2_4f']:7.3f} {r['delta_4f']:+8.3f} "
            f"{r['z_glyph_4f']:10.2f} {r['worst_day_delta']:+11.3f} {r['R_at_100_delta']:+8.4f}"
        )

    print("\nBonus exp43 utility Fold-0:")
    print(
        f"  mice1 Δ={util_bonus['mice1']['delta']:+.4f}  mice2 Δ={util_bonus['mice2']['delta']:+.4f}  "
        f"mean Δ={util_bonus['mean_delta']:+.4f}"
    )

    print("\n" + "=" * 88)
    print(f"GATE VERDICT: {gate['verdict']}")
    print(
        f"  best={gate['best_arm']} Δ4f={gate['best_delta_4f']:+.3f} z={gate['best_z_glyph_4f']:.2f} "
        f"worstΔ={gate['best_worst_day_delta']:+.3f} pos={gate['best_n_folds_positive']}/4 "
        f"s5_dead={gate['session5_dead_or_drifted']}"
    )
    print(f"  checks={gate['promote_checks']}")
    print(f"  next: {gate['next']}")
    print("STOP — ALLOW_KAGGLE_SUBMIT = False")
    print("=" * 88)


def main():
    t0 = time.time()
    assert ALLOW_KAGGLE_SUBMIT is False
    audit = step1_session5_audit()
    step2_out, table, util_bonus, mean4 = step2_fourfold(audit)
    gate = gate_verdict(table, audit)
    report = {
        "experiment": "EXP91_T2_4FOLD",
        "tag_note": "All target-day r_split / day-affinity arms are TRANSDUCTIVE",
        "ALLOW_KAGGLE_SUBMIT": False,
        "elapsed_sec": time.time() - t0,
        "session5_audit": audit,
        "fourfold": {k: v for k, v in step2_out.items() if k != "per_fold_mouse"},
        "per_fold_mouse": step2_out["per_fold_mouse"],
        "table": table,
        "util43_bonus_f0": util_bonus,
        "gate": gate,
    }
    save("REPORT_exp91.json", report)
    print_report(audit, table, util_bonus, gate)
    log(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
