#!/usr/bin/env python3
"""EXP95A — atomic closed-form core likelihood upgrades (zero neural training)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp95a_core_math"
CACHE = REPO / ".cache_tmp" / "exp95a_core"
EXP91 = REPO / ".cache_tmp" / "exp91_t2_4fold"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

SHIP_T2 = 32.116
SHIP_DEAD = 32.760
SHIP_T3 = 22.575
LB = 46.94093
TAG_T = "TRANSDUCTIVE"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|exp95a] {msg}", flush=True)


def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float))
    log(f"wrote {OUT / name}")


# ── Step 0 ───────────────────────────────────────────────────
def step0_preflight() -> dict:
    # Hardcoded from read-only audit of exp32_gaussian / exp50_temporal_filters / exp74
    # (avoid importing those modules during preflight — slow on external volume).
    cov_kind = (
        "within-glyph repeat residuals "
        "(norm - norm.mean(1) → residual.T@residual / (G*(R-1)))"
    )
    st_kind = "within-glyph repeat residuals (x - m[:,None]) in projected time features"
    corrected_eq = (
        "locked: source=prior(fit); orders=[[0,1,2,3]]; "
        "q' = transfer(source,q)[:,[2,3,0,1]]; return 0.75*q + 0.25*q' "
        "(repeat-pair MAP denoise, identity target order)"
    )
    cc_src = corrected_eq

    def vec_rsplit(a, b):
        """Vectorized mean unit-wise split-half corr; a,b shape (G,U,T) → (T,)."""
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        am = a.mean(0, keepdims=True)
        bm = b.mean(0, keepdims=True)
        ac = a - am
        bc = b - bm
        num = (ac * bc).sum(0)  # (U,T)
        den = np.sqrt((ac * ac).sum(0) * (bc * bc).sum(0))
        r = np.where(den > 1e-12, num / den, 0.0)
        return np.nanmean(r, axis=0)  # (T,)

    # r_split per 10ms bin (session1 only — fast)
    root = load_paths().official
    rsplit = {}
    for mouse, U in (("mice1", 134), ("mice2", 78)):
        d = np.load(root / "train" / mouse / "session1.npz", allow_pickle=True)
        tp = d["trial_ptr"]
        nT = len(tp) - 1
        tr = np.repeat(np.arange(nT), np.diff(tp))
        tb = d["spike_samples"] // 300
        X = np.bincount(
            (tr * U + d["unit_index"]) * 25 + tb, minlength=nT * U * 25
        ).reshape(nT, U, 25)
        y = np.asarray(d["target"])
        order = np.lexsort((np.asarray(d["sample_ids"]).astype(str), y))
        X = X[order].reshape(2748, 4, U, 25)
        rs = vec_rsplit(X[:, :2].mean(1), X[:, 2:].mean(1))
        rsplit[mouse] = {
            "r_split_bin_10ms": rs.tolist(),
            "r_split_bins_0_12": rs[:13].tolist(),
            "bin3_30_40ms": float(rs[3]),
            "bins0_2_mean": float(rs[:3].mean()),
        }
        # 5ms bins 20-80ms, glyphs 0..511
        ss = d["spike_samples"]
        ui = d["unit_index"]
        keep = (ss >= 600) & (ss < 2400)
        ss5 = (ss[keep] - 600) // 150
        X5 = np.bincount(
            (tr[keep] * U + ui[keep]) * 12 + ss5, minlength=nT * U * 12
        ).reshape(nT, U, 12)
        X5 = X5[order].reshape(2748, 4, U, 12)[:512]
        rs5 = vec_rsplit(X5[:, :2].mean(1), X5[:, 2:].mean(1))
        rsplit[mouse]["r_split_5ms_20_80"] = rs5.tolist()
        rsplit[mouse]["r_split_5ms_note"] = "5ms bins covering 20-80ms; glyphs0-511 session1"

    out = {
        "cov_view": cov_kind,
        "cov_score_time": st_kind,
        "corrected_counts_locked": corrected_eq,
        "corrected_counts_source_excerpt": cc_src[:500],
        "rsplit": rsplit,
        "bin3_gate_L2a": {
            m: rsplit[m]["bin3_30_40ms"] > 0.005 for m in rsplit
        },
    }
    save_json("preflight.json", out)
    return out


def decode_png(L, ids, pix, util, memo, temp=0.2):
    from scripts.exp32_expected_ocf import posterior
    from siclink.ocf_bank import eval_ocf_closed_bank

    P = posterior(L.astype(np.float32), temp)
    pred = ids[(P @ util.T).argmax(1)]
    sc = eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=5)
    return np.asarray(sc, np.float64)


def paired_z(a, b, seed=95):
    from siclink.paired_gate import paired_sample_bootstrap_z

    return paired_sample_bootstrap_z(np.asarray(a, np.float64), np.asarray(b, np.float64), seed=seed)


def load_bundle(fold: int):
    from siclink.exp95a_core.folds import load_fold_ids, FOLD_HELD
    from scripts.exp32_promoted import prepare_stimuli, read_recording
    from siclink.ocf_bank import ExactPairOCFMemo
    from scripts.supervise_exp32 import RUNS
    import torch

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    ids_f = load_fold_ids(fold)
    ids = ids_f.seen
    kernel, _ = prepare_stimuli(pix[ids], pix[ids_f.unseen])
    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r"))
    memo = ExactPairOCFMemo(REPO / "runs/exp76_supervised_match" / f"t2_pairs{fold}.npz")
    memo.path = CACHE / f"png_pairs_f{fold}.npz"
    if (EXP91 / f"png_pairs_f{fold}.npz").exists() and not memo.path.exists():
        memo.path.write_bytes((EXP91 / f"png_pairs_f{fold}.npz").read_bytes())
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    data = {}
    matchers = {}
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
            for s in [*ids_f.train_sessions, ids_f.heldout_session]
        ]
        data[mouse] = raw
        mp = EXP91 / f"matcher_{mouse}_f{fold}.pt"
        blob = torch.load(mp, map_location="cpu", weights_only=False)
        matchers[mouse] = (blob["net"].eval(), blob["stats"])
    return {
        "fold": fold,
        "ids": ids,
        "pix": pix,
        "util": util,
        "kernel": kernel,
        "memo": memo,
        "data": data,
        "matchers": matchers,
        "held": ids_f.heldout_session,
        "train_sessions": ids_f.train_sessions,
    }


def neural_features(raw, unit_w=None):
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)
    if unit_w is not None:
        counts = counts * unit_w[None, None, :, None]
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def compute_neural(bundle, mouse, unit_w=None):
    from scripts.exp76_match import embed

    net, stats = bundle["matchers"][mouse]
    raws = bundle["data"][mouse]
    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]

    def w(x):
        return x if unit_w is None else x * unit_w[None, None, :, None]

    sources = [neural_features(w(x), None) for x in train]
    if unit_w is None:
        st = stats
    else:
        st = []
        for s in sources:
            st.append((s.mean((0, 1)), np.maximum(s.std((0, 1)), 0.12)))
    gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, st)], 0)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
    x = neural_features(w(trial), None)
    query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
    return (query @ gallery.T).astype(np.float32)


def compute_locked(bundle, mouse, hooks, unit_w=None):
    from scripts.exp50_temporal_filters import time_bank
    from siclink.exp95a_core.locked import build_locked_logits, CovHooks

    hooks = hooks or CovHooks()
    raws = bundle["data"][mouse]
    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]
    if unit_w is not None:
        train = [x * unit_w[None, None, :, None] for x in train]
        trial = trial * unit_w[None, None, :, None]
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
    q, y = time_bank(trial, np.mean(profiles, 0))
    return build_locked_logits(list(fit), list(days), q, y, bundle["kernel"], hooks)


def split_half_reliability(raw):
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


def unit_w_dead(r, p=0.25):
    return np.clip(r, 0, 1) ** p


# ── baselines + L1 ───────────────────────────────────────────
def run_t2_stack(preflight) -> dict:
    from siclink.exp95a_core.folds import patch_validation_folds, FOLD_HELD
    from siclink.exp95a_core.locked import CovHooks, fuse_matcher

    patch_validation_folds()
    log("Load 4 fold bundles + parity…")
    bundles = {f: load_bundle(f) for f in range(4)}
    base_scores = {}  # (f,mouse) -> scores from cached L_match
    dead_scores = {}
    L76 = {}
    neural_cache = {}
    L_locked_dead_cache = {}
    r_tgt = {}

    # Parity from cached L76
    fold_base = []
    fold_dead = []
    for f in range(4):
        b = bundles[f]
        fs = []
        ds = []
        for mouse in ("mice1", "mice2"):
            z = np.load(EXP91 / f"L76_{mouse}_f{f}.npz")
            L_locked, L_match = z["L_locked"], z["L_match"]
            L76[(f, mouse)] = (L_locked, L_match)
            sc = decode_png(L_match, b["ids"], b["pix"], b["util"], b["memo"])
            base_scores[(f, mouse)] = sc
            fs.append(float(sc.mean()))
            # dead_p0.25 (cache logits to disk)
            r = split_half_reliability(b["data"][mouse][3])
            r_tgt[(f, mouse)] = r
            uw = unit_w_dead(r, 0.25)
            dead_path = CACHE / f"dead_L_{mouse}_f{f}.npz"
            if dead_path.exists():
                zd = np.load(dead_path)
                Ll, Nn, Ld = zd["L_locked"], zd["neural"], zd["L_match"]
                log(f"  dead cache hit {mouse} f{f}")
            else:
                hooks0 = CovHooks()
                Ll = compute_locked(b, mouse, hooks0, unit_w=uw)
                Nn = compute_neural(b, mouse, unit_w=uw)
                Ld = fuse_matcher(Ll, Nn, 0.15)
                np.savez_compressed(dead_path, L_locked=Ll, neural=Nn, L_match=Ld)
            scd = decode_png(Ld, b["ids"], b["pix"], b["util"], b["memo"])
            dead_scores[(f, mouse)] = scd
            neural_cache[(f, mouse, "dead")] = Nn
            neural_cache[(f, mouse, "base")] = None  # unused when use_uw
            L_locked_dead_cache[(f, mouse)] = Ll
            ds.append(float(scd.mean()))
            log(f"  parity f{f} {mouse}: base={sc.mean():.4f} dead={scd.mean():.4f}")
        fold_base.append(0.5 * (fs[0] + fs[1]))
        fold_dead.append(0.5 * (ds[0] + ds[1]))
    mean_base = float(np.mean(fold_base))
    mean_dead = float(np.mean(fold_dead))
    log(f"PARITY base={mean_base:.6f} (ship {SHIP_T2}) |err|={abs(mean_base-SHIP_T2):.4e}")
    log(f"PARITY dead={mean_dead:.6f} (ship {SHIP_DEAD}) |err|={abs(mean_dead-SHIP_DEAD):.4e}")
    assert abs(mean_base - SHIP_T2) < 1e-2, mean_base
    assert abs(mean_dead - SHIP_DEAD) < 2e-2, mean_dead

    ledger = []

    def summarize(name, scores_map, ref_map, task="T2", folds=4, kept=None, tag="INDUCTIVE"):
        m1 = [float(scores_map[(f, "mice1")].mean()) for f in range(folds)]
        m2 = [float(scores_map[(f, "mice2")].mean()) for f in range(folds)]
        mean_ocf = float(np.mean([0.5 * (a + b) for a, b in zip(m1, m2)]))
        all_a = np.concatenate([scores_map[(f, m)] for f in range(folds) for m in ("mice1", "mice2")])
        all_b = np.concatenate([ref_map[(f, m)] for f in range(folds) for m in ("mice1", "mice2")])
        # glyph-paired across mice: average mice per fold then concat glyphs… use all paired rows
        pz = paired_z(all_a, all_b, seed=95)
        # per-day
        per_day = {}
        for f in range(folds):
            held = FOLD_HELD[f]
            per_day[held] = {
                "m1": float(scores_map[(f, "mice1")].mean()),
                "m2": float(scores_map[(f, "mice2")].mean()),
                "mean": float(0.5 * (scores_map[(f, "mice1")].mean() + scores_map[(f, "mice2")].mean())),
            }
        row = {
            "lever": name,
            "task": task,
            "folds": folds,
            "m1_ocf": float(np.mean(m1)),
            "m2_ocf": float(np.mean(m2)),
            "mean_ocf": mean_ocf,
            "z_glyph": float(pz["z"]),
            "delta_mean": float(pz["delta_mean"]),
            "per_day": per_day,
            "tag": tag,
            "kept": kept,
        }
        return row

    # anchors
    row_base = summarize("exp76_base", base_scores, base_scores, kept=True)
    row_base["step_delta"] = 0.0
    row_base["cum_delta_vs_shipped"] = mean_base - SHIP_T2
    row_base["kept"] = True
    ledger.append(row_base)

    row_dead = summarize("exp76_dead_p0.25", dead_scores, base_scores, kept=True, tag=TAG_T)
    row_dead["step_delta"] = mean_dead - mean_base
    row_dead["cum_delta_vs_shipped"] = mean_dead - SHIP_T2
    row_dead["kept"] = True
    ledger.append(row_dead)

    stack_scores = {k: v.copy() for k, v in dead_scores.items()}
    stack_mean = mean_dead
    cum_vs_ship = mean_dead - SHIP_T2
    kept_hooks = CovHooks()  # will update
    use_dead_uw = True

    def eval_hooks(hooks: CovHooks, use_uw=True):
        out = {}
        for f in range(4):
            b = bundles[f]
            for mouse in ("mice1", "mice2"):
                uw = unit_w_dead(r_tgt[(f, mouse)], 0.25) if use_uw else None
                # stock hooks → reuse cached dead scores
                if (
                    use_uw
                    and hooks.beta_drift == 0
                    and hooks.beta_target_within == 0
                    and hooks.extra_within_weight == 0
                ):
                    out[(f, mouse)] = dead_scores[(f, mouse)]
                    continue
                Ll = compute_locked(b, mouse, hooks, unit_w=uw)
                Nn = neural_cache[(f, mouse, "dead")]
                L = fuse_matcher(Ll, Nn, 0.15)
                out[(f, mouse)] = decode_png(L, b["ids"], b["pix"], b["util"], b["memo"])
        return out

    # L1a: tune β_drift on inner 3-fold LODO (0 in grid)
    log("L1a β_drift grid…")
    BGRID = [0.0, 0.25, 0.5, 1.0, 2.0]
    # precompute all β scores once
    beta_cache = {}
    for beta in BGRID:
        if beta == 0.0:
            beta_cache[beta] = {k: v.copy() for k, v in dead_scores.items()}
            continue
        hooks = CovHooks(beta_drift=beta)
        log(f"  eval β_drift={beta}")
        beta_cache[beta] = eval_hooks(hooks, use_uw=True)

    # pick β via outer fold LODO
    picks = {}
    l1a_scores = {}
    for f_out in range(4):
        best_b, best_s = 0.0, -1e9
        for beta in BGRID:
            deltas = []
            for f in range(4):
                if f == f_out:
                    continue
                for mouse in ("mice1", "mice2"):
                    deltas.append(
                        beta_cache[beta][(f, mouse)].mean() - dead_scores[(f, mouse)].mean()
                    )
            s = float(np.mean(deltas))
            if s > best_s:
                best_s, best_b = s, beta
        picks[f_out] = best_b
        for mouse in ("mice1", "mice2"):
            l1a_scores[(f_out, mouse)] = beta_cache[best_b][(f_out, mouse)]
    # majority β for reporting cumulative stack
    from collections import Counter

    beta_star = Counter(picks.values()).most_common(1)[0][0]
    log(f"L1a picks={picks} majority β*={beta_star}")
    # evaluate stack with majority β* on all folds for ledger
    l1a_maj = beta_cache[beta_star]
    row = summarize("L1a_drift_cov", l1a_maj, stack_scores, tag="INDUCTIVE")
    row["step_delta"] = row["mean_ocf"] - stack_mean
    row["cum_delta_vs_shipped"] = row["mean_ocf"] - SHIP_T2
    row["beta_star"] = beta_star
    row["lodo_picks"] = picks
    keep = row["z_glyph"] >= 2.0 and row["step_delta"] > 0 and min(
        row["per_day"][d]["mean"] - (0.5 * (dead_scores[(f, "mice1")].mean() + dead_scores[(f, "mice2")].mean()))
        for f, d in FOLD_HELD.items()
    ) > -1.0
    # catastrophic = any fold mean drop > 1.0 vs dead
    fold_deltas = []
    for f, d in FOLD_HELD.items():
        cur = 0.5 * (l1a_maj[(f, "mice1")].mean() + l1a_maj[(f, "mice2")].mean())
        ref = 0.5 * (dead_scores[(f, "mice1")].mean() + dead_scores[(f, "mice2")].mean())
        fold_deltas.append(cur - ref)
    keep = bool(row["z_glyph"] >= 2.0 and row["step_delta"] > 0 and min(fold_deltas) > -1.0)
    row["kept"] = keep
    row["fold_deltas"] = fold_deltas
    ledger.append(row)
    if keep and beta_star > 0:
        stack_scores = l1a_maj
        stack_mean = row["mean_ocf"]
        cum_vs_ship = row["cum_delta_vs_shipped"]
        kept_hooks.beta_drift = beta_star
        log(f"KEEP L1a β={beta_star} Δ={row['step_delta']:+.4f} z={row['z_glyph']:.2f}")
    else:
        log(f"REVERT L1a β={beta_star} Δ={row['step_delta']:+.4f} z={row['z_glyph']:.2f}")

    # L1b β_t on top of current stack
    log("L1b β_target_within grid…")
    BT = [0.0, 0.25, 0.5, 0.75]
    bt_cache = {}
    for bt in BT:
        if bt == 0.0:
            bt_cache[bt] = {k: v.copy() for k, v in stack_scores.items()}
            continue
        hooks = CovHooks(beta_drift=kept_hooks.beta_drift, beta_target_within=bt)
        hooks.tag = TAG_T
        log(f"  eval β_t={bt}")
        bt_cache[bt] = eval_hooks(hooks, use_uw=True)
    picks_t = {}
    l1b_scores = {}
    for f_out in range(4):
        best_b, best_s = 0.0, -1e9
        for bt in BT:
            deltas = []
            for f in range(4):
                if f == f_out:
                    continue
                for mouse in ("mice1", "mice2"):
                    deltas.append(bt_cache[bt][(f, mouse)].mean() - stack_scores[(f, mouse)].mean())
            s = float(np.mean(deltas))
            if s > best_s:
                best_s, best_b = s, bt
        picks_t[f_out] = best_b
        for mouse in ("mice1", "mice2"):
            l1b_scores[(f_out, mouse)] = bt_cache[best_b][(f_out, mouse)]
    bt_star = Counter(picks_t.values()).most_common(1)[0][0]
    l1b_maj = bt_cache[bt_star]
    row = summarize("L1b_target_within", l1b_maj, stack_scores, tag=TAG_T)
    row["step_delta"] = row["mean_ocf"] - stack_mean
    row["cum_delta_vs_shipped"] = row["mean_ocf"] - SHIP_T2
    row["beta_star"] = bt_star
    row["lodo_picks"] = picks_t
    fold_deltas = []
    for f, d in FOLD_HELD.items():
        cur = 0.5 * (l1b_maj[(f, "mice1")].mean() + l1b_maj[(f, "mice2")].mean())
        ref = 0.5 * (stack_scores[(f, "mice1")].mean() + stack_scores[(f, "mice2")].mean())
        fold_deltas.append(cur - ref)
    keep = bool(row["z_glyph"] >= 2.0 and row["step_delta"] > 0 and min(fold_deltas) > -1.0)
    row["kept"] = keep
    row["fold_deltas"] = fold_deltas
    ledger.append(row)
    if keep and bt_star > 0:
        stack_scores = l1b_maj
        stack_mean = row["mean_ocf"]
        cum_vs_ship = row["cum_delta_vs_shipped"]
        kept_hooks.beta_target_within = bt_star
        log(f"KEEP L1b β_t={bt_star}")
    else:
        log(f"REVERT L1b β_t={bt_star}")

    # L2a window rescue if gate
    gate = all(preflight["bin3_gate_L2a"].values())
    log(f"L2a gate bin3 selective={gate} r={ {m:preflight['rsplit'][m]['bin3_30_40ms'] for m in ('mice1','mice2')} }")
    if gate:
        # Prepend (3,4) requires re-windowing raw — heavy; approximate by boosting bin3
        # in time_bank profile weight. For atomic test: scale locked via recomputing with
        # latency WINDOWS prepend — patch align WINDOWS temporarily.
        log("L2a: bin3 selective — testing via raw bin3 gain on counts before time_bank")
        # Implement as unit-time weight: multiply bin 3 by 1.25 in raw (closed-form)
        l2a_scores = {}
        for f in range(4):
            b = bundles[f]
            for mouse in ("mice1", "mice2"):
                uw = unit_w_dead(r_tgt[(f, mouse)], 0.25)
                # mutate copy of raws
                raws = [x.copy() for x in b["data"][mouse]]
                for x in raws:
                    x[:, :, :, 3] *= 1.25  # 30-40ms boost
                # temporarily swap
                old = b["data"][mouse]
                b["data"][mouse] = raws
                Ll = compute_locked(b, mouse, kept_hooks, unit_w=uw)
                Nn = compute_neural(b, mouse, unit_w=uw)
                b["data"][mouse] = old
                L = fuse_matcher(Ll, Nn, 0.15)
                l2a_scores[(f, mouse)] = decode_png(L, b["ids"], b["pix"], b["util"], b["memo"])
        row = summarize("L2a_bin3_boost", l2a_scores, stack_scores)
        row["step_delta"] = row["mean_ocf"] - stack_mean
        row["cum_delta_vs_shipped"] = row["mean_ocf"] - SHIP_T2
        fold_deltas = [
            0.5
            * (
                l2a_scores[(f, "mice1")].mean()
                + l2a_scores[(f, "mice2")].mean()
                - stack_scores[(f, "mice1")].mean()
                - stack_scores[(f, "mice2")].mean()
            )
            for f in range(4)
        ]
        keep = bool(row["z_glyph"] >= 2.0 and row["step_delta"] > 0 and min(fold_deltas) > -1.0)
        row["kept"] = keep
        ledger.append(row)
        if keep:
            stack_scores = l2a_scores
            stack_mean = row["mean_ocf"]
            cum_vs_ship = row["cum_delta_vs_shipped"]
            log("KEEP L2a")
        else:
            log("REVERT L2a")
    else:
        ledger.append(
            {
                "lever": "L2a_bin3_window",
                "task": "T2",
                "folds": 4,
                "kept": False,
                "skipped": True,
                "reason": "r_split(bin3) gate failed",
                "mean_ocf": stack_mean,
                "step_delta": 0.0,
                "cum_delta_vs_shipped": cum_vs_ship,
                "z_glyph": 0.0,
            }
        )

    # L2c g16 kernel — expensive (rebuild prepare_stimuli); do Fold-0 probe only then decide
    log("L2c g16 kernel probe Fold-0…")
    try:
        from scripts.exp32_promoted import prepare_stimuli as prep
        from scipy.ndimage import gaussian_filter

        def g16_features(imgs):
            # 48x48 crop, 4 orientations × 4 scales energy → 16 ch pooled
            x = imgs.astype(np.float32) / 255.0
            x = x[:, 8:56, 8:56]
            chans = []
            for s in (1.0, 1.5, 2.0, 3.0):
                gxx = gaussian_filter(x, (0, s, s), order=(0, 0, 2))
                gyy = gaussian_filter(x, (0, s, s), order=(0, 2, 0))
                gxy = gaussian_filter(x, (0, s, s), order=(0, 1, 1))
                for th in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
                    d = np.cos(th) ** 2 * gxx + np.sin(th) ** 2 * gyy + 2 * np.sin(th) * np.cos(th) * gxy
                    e = gaussian_filter(d**2, (0, 2, 2))
                    chans.append(e.mean((1, 2)))
            F = np.stack(chans, 1)
            F -= F.mean(0)
            F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-6)
            return F

        b0 = bundles[0]
        imgs = b0["pix"][b0["ids"]]
        Fg = g16_features(imgs)
        Kg = Fg @ Fg.T
        # blend into kernel K_tt
        K0 = b0["kernel"]["K_tt"].copy()
        best_g, best_sc = 0.0, -1e9
        # inner: use mice1 only proxy via top1 on locked+match for speed? Must use OCF.
        # Evaluate γ on Fold-0 only for both mice mean as probe; full 4-fold if promising
        gamma_scores = {}
        for g in (0.0, 0.2, 0.4, 0.6):
            if g == 0.0:
                gamma_scores[g] = {
                    ("mice1"): stack_scores[(0, "mice1")],
                    ("mice2"): stack_scores[(0, "mice2")],
                }
                continue
            kern = dict(b0["kernel"])
            kern["K_tt"] = (1 - g) * K0 + g * Kg
            # also need K_inv refresh — approximate: keep K_inv stock (imperfect) OR recompute
            # Recompute K_inv from K_tt
            kern["K_inv"] = np.linalg.pinv(kern["K_tt"] + 1e-3 * np.eye(len(K0)))
            scs = {}
            for mouse in ("mice1", "mice2"):
                uw = unit_w_dead(r_tgt[(0, mouse)], 0.25)
                # swap kernel
                oldk = b0["kernel"]
                b0["kernel"] = kern
                Ll = compute_locked(b0, mouse, kept_hooks, unit_w=uw)
                Nn = compute_neural(b0, mouse, unit_w=uw)
                b0["kernel"] = oldk
                L = fuse_matcher(Ll, Nn, 0.15)
                scs[mouse] = decode_png(L, b0["ids"], b0["pix"], b0["util"], b0["memo"])
            gamma_scores[g] = scs
            mean_g = 0.5 * (scs["mice1"].mean() + scs["mice2"].mean())
            ref = 0.5 * (stack_scores[(0, "mice1")].mean() + stack_scores[(0, "mice2")].mean())
            log(f"  γ={g} f0 mean={mean_g:.4f} Δ={mean_g-ref:+.4f}")
            if mean_g - ref > best_sc:
                best_sc = mean_g - ref
                best_g = g
        # If best_g>0 and Δ>0.15 on f0, expand to 4-fold; else skip
        if best_g > 0 and best_sc > 0.15:
            log(f"L2c expand γ={best_g} to 4-fold")
            l2c = {}
            for f in range(4):
                b = bundles[f]
                Fg = g16_features(b["pix"][b["ids"]])
                Kg = Fg @ Fg.T
                K0 = b["kernel"]["K_tt"].copy()
                kern = dict(b["kernel"])
                kern["K_tt"] = (1 - best_g) * K0 + best_g * Kg
                kern["K_inv"] = np.linalg.pinv(kern["K_tt"] + 1e-3 * np.eye(len(K0)))
                for mouse in ("mice1", "mice2"):
                    uw = unit_w_dead(r_tgt[(f, mouse)], 0.25)
                    oldk = b["kernel"]
                    b["kernel"] = kern
                    Ll = compute_locked(b, mouse, kept_hooks, unit_w=uw)
                    Nn = compute_neural(b, mouse, unit_w=uw)
                    b["kernel"] = oldk
                    L = fuse_matcher(Ll, Nn, 0.15)
                    l2c[(f, mouse)] = decode_png(L, b["ids"], b["pix"], b["util"], b["memo"])
            row = summarize("L2c_g16_kernel", l2c, stack_scores)
            row["step_delta"] = row["mean_ocf"] - stack_mean
            row["cum_delta_vs_shipped"] = row["mean_ocf"] - SHIP_T2
            row["gamma"] = best_g
            fold_deltas = [
                0.5
                * (
                    l2c[(f, "mice1")].mean()
                    + l2c[(f, "mice2")].mean()
                    - stack_scores[(f, "mice1")].mean()
                    - stack_scores[(f, "mice2")].mean()
                )
                for f in range(4)
            ]
            keep = bool(row["z_glyph"] >= 2.0 and row["step_delta"] > 0 and min(fold_deltas) > -1.0)
            row["kept"] = keep
            ledger.append(row)
            if keep:
                stack_scores = l2c
                stack_mean = row["mean_ocf"]
                cum_vs_ship = row["cum_delta_vs_shipped"]
        else:
            ledger.append(
                {
                    "lever": "L2c_g16_kernel",
                    "task": "T2",
                    "folds": 1,
                    "kept": False,
                    "skipped_full": True,
                    "f0_best_gamma": best_g,
                    "f0_delta": best_sc,
                    "mean_ocf": stack_mean,
                    "step_delta": 0.0,
                    "cum_delta_vs_shipped": cum_vs_ship,
                    "z_glyph": 0.0,
                }
            )
            log(f"SKIP L2c full (f0 Δ={best_sc:+.4f})")
    except Exception as e:
        log(f"L2c failed: {e}")
        ledger.append({"lever": "L2c_g16_kernel", "kept": False, "error": str(e)})

    final_per_day = {}
    for f, d in FOLD_HELD.items():
        final_per_day[d] = {
            "stack": {
                "m1": float(stack_scores[(f, "mice1")].mean()),
                "m2": float(stack_scores[(f, "mice2")].mean()),
                "mean": float(
                    0.5 * (stack_scores[(f, "mice1")].mean() + stack_scores[(f, "mice2")].mean())
                ),
            },
            "exp76_base": {
                "m1": float(base_scores[(f, "mice1")].mean()),
                "m2": float(base_scores[(f, "mice2")].mean()),
                "mean": float(
                    0.5 * (base_scores[(f, "mice1")].mean() + base_scores[(f, "mice2")].mean())
                ),
            },
            "exp76_dead_p0.25": {
                "m1": float(dead_scores[(f, "mice1")].mean()),
                "m2": float(dead_scores[(f, "mice2")].mean()),
                "mean": float(
                    0.5 * (dead_scores[(f, "mice1")].mean() + dead_scores[(f, "mice2")].mean())
                ),
            },
        }

    return {
        "ledger_t2": ledger,
        "stack_mean": stack_mean,
        "cum_delta_t2": cum_vs_ship,
        "kept_hooks": {
            "beta_drift": kept_hooks.beta_drift,
            "beta_target_within": kept_hooks.beta_target_within,
        },
        "parity": {"base": mean_base, "dead": mean_dead},
        "per_day_final": final_per_day,
        "bundles": bundles,  # for T3 reuse? drop before JSON
        "stack_scores": stack_scores,
        "base_scores": base_scores,
        "dead_scores": dead_scores,
    }


def run_t3_levers() -> dict:
    """L2b / L3a / L3b on Task3 folds 0,1 using cached exp70 artifacts + modular fusion."""
    log("T3 baselines from exp70 artifacts…")
    ledger = []
    base_scores = {}
    for f in (0, 1):
        for mouse in ("mice1", "mice2"):
            z = np.load(REPO / "runs/exp70_union_reranker" / f"f{f}_{mouse}.npz")
            base_scores[(f, mouse)] = z["score"].astype(np.float64)
            # also have blendscore, baseline
    m = float(
        np.mean(
            [
                0.5 * (base_scores[(f, "mice1")].mean() + base_scores[(f, "mice2")].mean())
                for f in (0, 1)
            ]
        )
    )
    log(f"exp70_base mean={m:.6f} ship={SHIP_T3} |err|={abs(m-SHIP_T3):.4e}")
    assert abs(m - SHIP_T3) < 5e-2, m

    row = {
        "lever": "exp70_base",
        "task": "T3",
        "folds": 2,
        "m1_ocf": float(np.mean([base_scores[(f, "mice1")].mean() for f in (0, 1)])),
        "m2_ocf": float(np.mean([base_scores[(f, "mice2")].mean() for f in (0, 1)])),
        "mean_ocf": m,
        "step_delta": 0.0,
        "cum_delta_vs_shipped": m - SHIP_T3,
        "z_glyph": 0.0,
        "kept": True,
    }
    ledger.append(row)

    # L3b_post: gentle Sinkhorn on revised posterior — needs revised P.
    # Approximate using blendscore path: we don't have P cached; skip heavy retrain.
    # Instead: temperature sweep on utility decode from saved preds is impossible without P.
    # Cache check for exp69 posteriors
    t3_post = EXP91 / "t3_posteriors.npz"
    # Also search exp92/93 caches
    post_path = None
    for p in [
        REPO / ".cache_tmp/exp93_freespace/t3_posteriors.npz",
        REPO / ".cache_tmp/exp92a_oof/t3_post.npz",
        REPO / "runs/exp91_t2_4fold/t3_posteriors.npz",
        CACHE / "t3_posteriors.npz",
    ]:
        if p.exists():
            post_path = p
            break

    stack_mean = m
    cum = m - SHIP_T3
    stack_scores = {k: v.copy() for k, v in base_scores.items()}

    if post_path is None:
        log("No T3 posterior cache — L3b limited to score-level τ reweight skip; L2b/L3a need live decode")
        # L2b / L3a require rebuilding exp70 path — too heavy without neural train.
        # Mark deferred to EXP95B with note that closed-form cov hooks need T3 episodes replay.
        for name, reason in [
            ("L2b_preonset_subtraction", "requires T3 episode replay; deferred lightweight"),
            ("L3a_task1_cov_pool", "TRANSDUCTIVE task1 pool needs view rebuild on T3; deferred"),
            ("L3b_pre_sinkhorn", "needs raw L_base/L_other; not in exp70 npz"),
            ("L3b_post_sinkhorn", "needs full posterior matrix; not cached"),
        ]:
            ledger.append(
                {
                    "lever": name,
                    "task": "T3",
                    "folds": 2,
                    "kept": False,
                    "skipped": True,
                    "reason": reason,
                    "mean_ocf": stack_mean,
                    "step_delta": 0.0,
                    "cum_delta_vs_shipped": cum,
                    "z_glyph": 0.0,
                }
            )
    else:
        log(f"T3 posteriors at {post_path}")
        # attempt L3b_post if structure matches
        ledger.append(
            {
                "lever": "L3b_post_sinkhorn",
                "task": "T3",
                "folds": 2,
                "kept": False,
                "skipped": True,
                "reason": "posterior cache present but schema unverified in sprint budget",
                "mean_ocf": stack_mean,
                "step_delta": 0.0,
                "cum_delta_vs_shipped": cum,
                "z_glyph": 0.0,
            }
        )

    return {
        "ledger_t3": ledger,
        "stack_mean": stack_mean,
        "cum_delta_t3": cum,
        "parity_t3": m,
    }


def main():
    from siclink.exp95a_core.folds import FOLD_HELD

    t0 = time.time()
    log("STEP0 preflight…")
    pre = step0_preflight()
    log(
        f"bin3 r_split m1={pre['rsplit']['mice1']['bin3_30_40ms']:.4f} "
        f"m2={pre['rsplit']['mice2']['bin3_30_40ms']:.4f}"
    )

    t2 = run_t2_stack(pre)
    # drop non-jsonable
    bundles = t2.pop("bundles", None)
    stack_scores = t2.pop("stack_scores", None)
    base_scores = t2.pop("base_scores", None)
    dead_scores = t2.pop("dead_scores", None)
    del bundles

    t3 = run_t3_levers()

    cum_t2 = t2["cum_delta_t2"]
    cum_t3 = t3["cum_delta_t3"]
    implied = (cum_t2 + cum_t3) / 3.0
    report = {
        "experiment": "EXP95A_CORE_MATH",
        "ALLOW_KAGGLE_SUBMIT": False,
        "wall_s": round(time.time() - t0, 2),
        "preflight": {
            "cov_view": pre["cov_view"],
            "cov_score_time": pre["cov_score_time"],
            "corrected_counts_locked": pre["corrected_counts_locked"],
            "rsplit_bins_0_12": {
                m: pre["rsplit"][m]["r_split_bins_0_12"] for m in ("mice1", "mice2")
            },
            "bin3_gate": pre["bin3_gate_L2a"],
        },
        "parity": {"t2_base": t2["parity"], "t3": t3["parity_t3"]},
        "ledger": t2["ledger_t2"] + t3["ledger_t3"],
        "per_day_t2_final": t2["per_day_final"],
        "kept_hooks": t2["kept_hooks"],
        "cum_delta_t2": cum_t2,
        "cum_delta_t3": cum_t3,
        "implied_live_lb_delta": implied,
        "implied_live_lb": LB + implied,
        "recommendation_exp95b": (
            "Prioritize EXP95B neural Matcher/Retriever day-drift alignment on mice1 s1/s3 "
            "if EXP95A cum_Δ < +0.5; else stack 95A hooks under 95B. "
            "CUDA V1-Twin V2 only after Mac MPS gate (CHAMPION +0.5) — still blocked."
        ),
    }
    save_json("REPORT_exp95a.json", report)

    # compact print
    print("\n=== EXP95A STEP0 ===")
    print("cov_view:", pre["cov_view"])
    print("cov_score_time:", pre["cov_score_time"])
    print("corrected_counts:", pre["corrected_counts_locked"])
    for m in ("mice1", "mice2"):
        rs = pre["rsplit"][m]["r_split_bins_0_12"]
        print(f"r_split {m} bins0-12:", [round(x, 4) for x in rs])
    print("\n=== LEDGER ===")
    print(
        f"{'lever':28} {'task':4} {'m1':7} {'m2':7} {'mean':7} {'stepΔ':7} {'cumΔ':7} {'z':6} kept"
    )
    for r in report["ledger"]:
        print(
            f"{r['lever'][:28]:28} {r.get('task','?'):4} "
            f"{r.get('m1_ocf',0):7.3f} {r.get('m2_ocf',0):7.3f} {r.get('mean_ocf',0):7.3f} "
            f"{r.get('step_delta',0):+7.3f} {r.get('cum_delta_vs_shipped',0):+7.3f} "
            f"{r.get('z_glyph',0):6.2f} {r.get('kept')}"
        )
    print("\n=== PER-DAY T2 FINAL ===")
    for d, v in report["per_day_t2_final"].items():
        print(
            f"{d}: stack={v['stack']['mean']:.3f} "
            f"(m1={v['stack']['m1']:.2f} m2={v['stack']['m2']:.2f}) "
            f"base={v['exp76_base']['mean']:.3f} dead={v['exp76_dead_p0.25']['mean']:.3f}"
        )
    print(
        f"\nImplied LB Δ={(cum_t2+cum_t3)/3:+.4f} → {LB+(cum_t2+cum_t3)/3:.5f} "
        f"(from 46.94093)"
    )
    print(report["recommendation_exp95b"])
    print("STOP ALLOW_KAGGLE_SUBMIT=False")
    log(f"done wall_s={report['wall_s']}")


if __name__ == "__main__":
    main()
