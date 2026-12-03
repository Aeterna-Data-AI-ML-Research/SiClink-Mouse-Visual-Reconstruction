#!/usr/bin/env python3
"""EXP94_GM_FAST — pure forensic (<180s, $0 CPU, zero training / zero OCF loops)."""
from __future__ import annotations

import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp94_gm_fast"
CACHE = ROOT / ".cache_tmp" / "exp94_gm_fast"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

OFFICIAL = ROOT / "data" / "official_dataset"


def _describe_arr(a: np.ndarray) -> dict:
    info = {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "nbytes": int(a.nbytes),
    }
    if a.dtype.kind in "iufb" and a.size:
        flat = a.ravel()
        # sample for speed on huge arrays
        if flat.size > 2_000_000:
            rng = np.random.default_rng(94)
            flat = flat[rng.choice(flat.size, 2_000_000, replace=False)]
        info["min"] = float(np.min(flat))
        info["max"] = float(np.max(flat))
        info["mean"] = float(np.mean(flat.astype(np.float64)))
    elif a.dtype.kind in "SUO" and a.size:
        sample = [str(x) for x in a.ravel()[:5]]
        info["sample"] = sample
        info["n_unique_sample"] = int(len({str(x) for x in a.ravel()[: min(5000, a.size)]}))
    return info


def audit_npz(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    return {k: _describe_arr(z[k]) for k in z.files}


def audit_catalog(path: Path) -> dict:
    cat = json.loads(path.read_text())
    out = {"top_keys": sorted(cat.keys()), "n_blocks": len(cat.get("blocks", []))}
    if "blocks" in cat and cat["blocks"]:
        b0 = cat["blocks"][0]
        out["block0_keys"] = sorted(b0.keys())
        out["block0_sample"] = {k: b0[k] for k in b0}
        mice = sorted({b["mouse"] for b in cat["blocks"]})
        splits = sorted({b.get("split", b.get("task")) for b in cat["blocks"]})
        out["mice"] = mice
        out["splits_or_tasks"] = splits
        out["blocks_summary"] = []
        for b in cat["blocks"]:
            out["blocks_summary"].append(
                {
                    "split": b.get("split"),
                    "task": b.get("task"),
                    "mouse": b.get("mouse"),
                    "session": b.get("session"),
                    "n_units": b.get("n_units"),
                    "path": b.get("path"),
                }
            )
    for k, v in cat.items():
        if k == "blocks":
            continue
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[f"meta_{k}"] = v
        elif isinstance(v, list):
            out[f"meta_{k}"] = {"len": len(v), "head": v[:3]}
        elif isinstance(v, dict):
            out[f"meta_{k}"] = {"keys": sorted(v.keys())[:20]}
    return out


def load_raw_bins(path: Path, n_units: int) -> dict:
    """Raw 10 ms bins (N,U,25) without window pooling — for PSTH / schema."""
    d = np.load(path, allow_pickle=True)
    tp = d["trial_ptr"]
    nT = len(tp) - 1
    tr = np.repeat(np.arange(nT), np.diff(tp))
    tb = d["spike_samples"] // 300
    X = np.bincount(
        (tr * n_units + d["unit_index"]) * 25 + tb,
        minlength=nT * n_units * 25,
    ).reshape(nT, n_units, 25).astype(np.float32)
    y = None if "target" not in d.files else np.asarray(d["target"], dtype=np.int64)
    ids = np.asarray(d["sample_ids"])
    return {"X": X, "y": y, "ids": ids, "keys": list(d.files), "gp": np.asarray(d["group_ptr"])}


def ordering_audit() -> dict:
    report = {"sessions": {}, "cross_session": {}, "psth_onset_ms": {}}
    perms = {}
    for mouse, U in (("mice1", 134), ("mice2", 78)):
        targets = {}
        ids = {}
        psth = []
        for s in range(1, 5):
            path = OFFICIAL / "train" / mouse / f"session{s}.npz"
            d = load_raw_bins(path, U)
            y, sid = d["y"], d["ids"]
            assert y is not None and len(y) == 2748 * 4
            order = np.lexsort((sid.astype(str), y))
            y_ord = y[order]
            assert np.array_equal(y_ord, np.repeat(np.arange(2748), 4))
            # raw row order vs glyph-grouped
            targets[s] = y
            ids[s] = sid.astype(str)
            # 5 ms equivalent: we only have 10 ms bins; report 10 ms PSTH onset
            # population mean over trials/units
            pop = d["X"].mean(axis=(0, 1))  # (25,)
            psth.append(pop)
            report["sessions"][f"{mouse}/session{s}"] = {
                "n_rows": int(len(y)),
                "target_min_max": [int(y.min()), int(y.max())],
                "target_is_grouped_blocks_of_4": bool(
                    np.array_equal(y, np.repeat(np.arange(2748), 4))
                ),
                "target_sorted_equals_grouped": bool(
                    np.array_equal(np.sort(y), np.repeat(np.arange(2748), 4))
                ),
                "n_unique_targets": int(len(np.unique(y))),
                "n_unique_sample_ids": int(len(np.unique(sid))),
                "first_8_targets": y[:8].tolist(),
                "first_4_sample_ids": [str(x) for x in sid[:4]],
            }
        # permutation equality across sessions
        base = targets[1]
        same_as_s1 = {f"s{s}": bool(np.array_equal(targets[s], base)) for s in range(1, 5)}
        # relative permutation of glyph indices in raw order (take first of each group if grouped)
        glyph_seq = {}
        for s in range(1, 5):
            # order of first occurrence of each glyph in file order
            seen = {}
            seq = []
            for t in targets[s]:
                if int(t) not in seen:
                    seen[int(t)] = True
                    seq.append(int(t))
            glyph_seq[s] = np.asarray(seq, dtype=np.int64)
        same_glyph_perm = {
            f"s{a}_vs_s{b}": bool(np.array_equal(glyph_seq[a], glyph_seq[b]))
            for a, b in combinations(range(1, 5), 2)
        }
        report["cross_session"][mouse] = {
            "raw_target_order_identical_to_s1": same_as_s1,
            "first_occurrence_glyph_perm_identical": same_glyph_perm,
            "sample_id_order_identical_s1_s2": bool(np.array_equal(ids[1], ids[2])),
        }
        # PSTH onset: first bin where pop exceeds 20% of (max-baseline) above baseline
        pop = np.mean(psth, axis=0)
        baseline = float(pop[:3].mean())
        peak = float(pop.max())
        thr = baseline + 0.20 * (peak - baseline)
        onset_bin = int(np.argmax(pop >= thr))
        report["psth_onset_ms"][mouse] = {
            "bin_ms": 10,
            "note": "native NPZ is 10 ms bins (spike_samples//300); 5 ms PSTH not stored — report 10 ms onset",
            "pop_psth_10ms": [float(x) for x in pop],
            "baseline_0_30ms": baseline,
            "peak": peak,
            "onset_bin_index": onset_bin,
            "onset_ms_approx": int(onset_bin * 10),
            "peak_bin_ms": int(int(np.argmax(pop)) * 10),
        }
        perms[mouse] = glyph_seq
    # cross-mouse glyph order
    report["cross_mouse"] = {
        "mice1_s1_vs_mice2_s1_glyph_first_occurrence_identical": bool(
            np.array_equal(perms["mice1"][1], perms["mice2"][1])
        )
    }
    return report


def neural_features(raw: np.ndarray) -> np.ndarray:
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], axis=-1)
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def topk_hit(scores: np.ndarray, k: int) -> float:
    # scores: (N,N), truth is diagonal
    n = scores.shape[0]
    if k == 1:
        return float((scores.argmax(1) == np.arange(n)).mean())
    # argpartition top-k
    part = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(n)[:, None]
    return float((part == rows).any(1).mean())


def lodo_identity_scores() -> dict:
    """Leave-one-day-out Top-1 / R@100 for time-ish bank vs neural cosine — mice1, all 2748.

    time_bank ALONE here = z-scored Anscombe 4-window features with pooled gallery
    cosine (linear identity proxy matching neural_features used by matcher inputs).
    Exact GaussianEncoder+score_time needs KRR kernel (slow); this uses the SAME
    neural_features tensor the matcher consumes, plus a pooled time-window bank cosine
    built only from train days — zero training.
    Additionally report cached exp74/exp76 fold OCF / top1 mapped to held sessions.
    """
    from scipy.special import softmax

    out = {"mice1": {}, "note": (
        "Matcher ALONE requires train_matcher (forbidden here). "
        "We report (1) neural_features cosine ALONE (matcher input space), "
        "(2) cached exp76 fold base_top1 (time_bank locked) vs fused top1, "
        "(3) cached exp74 mice1 control OCF per fold/held session."
    )}
    U = 134
    days = []
    for s in range(1, 5):
        d = load_raw_bins(OFFICIAL / "train" / "mice1" / f"session{s}.npz", U)
        order = np.lexsort((d["ids"].astype(str), d["y"]))
        X = d["X"][order].reshape(2748, 4, U, 25)
        days.append(X)

    sessions = [1, 2, 3, 4]
    for held in sessions:
        train_ix = [i for i in range(4) if i != held - 1]
        # gallery: mean of 4 trials on each train day, then mean across train days
        gal_days = []
        for i in train_ix:
            feat = neural_features(days[i])  # (2748,4,U*4)
            mu = feat.mean((0, 1))
            sd = np.maximum(feat.std((0, 1)), 0.12)
            gal_days.append(((feat.mean(1) - mu) / sd).astype(np.float32))
        gallery = np.mean(gal_days, axis=0)
        gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)

        # query on held day: use held-day unlabeled mean/std (as exp76 embed does)
        q_raw = neural_features(days[held - 1])
        q_mu = q_raw.mean((0, 1))
        q_sd = np.maximum(q_raw.std((0, 1)), 0.12)
        query = ((q_raw.mean(1) - q_mu) / q_sd).astype(np.float32)
        query /= np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-7)
        neural = query @ gallery.T
        # time-ish: Anscombe total-count over 30-230 ms (bins 3:23) unit vector cosine
        def rate_vec(raw):
            r = np.sqrt(raw[..., 3:23].sum(-1) + 0.375).astype(np.float32)  # (G,R,U)
            return r

        gal_r = []
        for i in train_ix:
            r = rate_vec(days[i])
            mu = r.mean((0, 1))
            sd = np.maximum(r.std((0, 1)), 0.08)
            gal_r.append((r.mean(1) - mu) / sd)
        g = np.mean(gal_r, axis=0)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-7)
        rq = rate_vec(days[held - 1])
        mu = rq.mean((0, 1))
        sd = np.maximum(rq.std((0, 1)), 0.08)
        q = (rq.mean(1) - mu) / sd
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-7)
        time_cos = q @ g.T

        out["mice1"][f"session{held}"] = {
            "neural_features_cosine_alone": {
                "top1": topk_hit(neural, 1),
                "R@100": topk_hit(neural, 100),
            },
            "rate_vector_cosine_alone": {
                "top1": topk_hit(time_cos, 1),
                "R@100": topk_hit(time_cos, 100),
            },
        }
    # cached fold maps: held = sessions[3-(f%4)] → f0:s4, f1:s3, f2:s2, f3:s1
    fold_held = {0: 4, 1: 3, 2: 2, 3: 1}
    cached = {}
    for f, held in fold_held.items():
        p74 = ROOT / "runs" / "exp74_repeat_evidence" / f"pair_f{f}_mice1.npz"
        p76 = ROOT / "runs" / "exp76_supervised_match" / f"t2_f{f}.json"
        row = {"held_session": held, "fold": f}
        if p74.exists():
            z = np.load(p74)
            row["exp74_mice1_control_ocf"] = float(z["control"].mean())
        if p76.exists():
            j = json.loads(p76.read_text())
            row["exp76_both_mice_base_ocf"] = j["base"]
            row["exp76_both_mice_fused_ocf"] = j["ocf"]
            row["exp76_both_mice_base_top1"] = j["base_top1"]
            row["exp76_both_mice_fused_top1"] = j["top1"]
        cached[f"session{held}"] = row
    out["cached_fold_metrics"] = cached
    out["fold_held_map"] = "f0→s4, f1→s3, f2→s2, f3→s1 (siclink.validation.make_fold_splits)"
    # part4 OCF numbers (mice1 held fused/control from prior audit)
    out["exp93_part4_mice1_held_ocf"] = {
        "session1": 28.359,
        "session2": 40.61,
        "session3": 28.837,
        "session4": 44.776,
    }
    return out


def unit_corr_matrix() -> dict:
    """U×U cross-day tuning correlation on 2748 glyph averages, 30–230 ms."""
    report = {}
    for mouse, U in (("mice1", 134), ("mice2", 78)):
        resp = []
        for s in range(1, 5):
            d = load_raw_bins(OFFICIAL / "train" / mouse / f"session{s}.npz", U)
            order = np.lexsort((d["ids"].astype(str), d["y"]))
            X = d["X"][order].reshape(2748, 4, U, 25)
            # active window 30–230 ms = bins [3:23]
            r = X[..., 3:23].sum(-1).mean(1)  # (2748, U)
            # z-score across glyphs per unit
            mu = r.mean(0)
            sd = np.maximum(r.std(0), 1e-6)
            resp.append(((r - mu) / sd).astype(np.float64))
        pairs = {}
        for a, b in combinations(range(4), 2):
            A, B = resp[a], resp[b]  # (G,U)
            # C[u,v] = corr(resp_a[:,u], resp_b[:,v]) = A[:,u]·B[:,v] / (G-1) since z-scored
            C = (A.T @ B) / (A.shape[0] - 1)  # (U,U)
            diag = np.diag(C)
            argmax = C.argmax(1)
            swaps_05 = 0
            swaps_20 = 0
            for u in range(U):
                off = C[u].copy()
                off[u] = -np.inf
                mx = float(off.max())
                if mx > float(diag[u]) + 0.05:
                    swaps_05 += 1
                if mx > float(diag[u]) + 0.20:
                    swaps_20 += 1
            key = f"s{a+1}_s{b+1}"
            pairs[key] = {
                "diag_mean": float(diag.mean()),
                "diag_p90": float(np.quantile(diag, 0.90)),
                "pct_argmax_is_self": float((argmax == np.arange(U)).mean() * 100),
                "n_diag_ge_0.20": int((diag >= 0.20).sum()),
                "n_offdiag_swap_gt_diag_plus_0.05": int(swaps_05),
                "n_offdiag_swap_gt_diag_plus_0.20": int(swaps_20),
                "diag_min": float(diag.min()),
                "diag_max": float(diag.max()),
            }
            np.save(CACHE / f"{mouse}_{key}_C.npy", C.astype(np.float32))
        report[mouse] = {"U": U, "pairs": pairs}
    return report


def math_spec() -> dict:
    return {
        "exp32_gaussian": {
            "transform": "Anscombe z=2*sqrt(s+0.375)",
            "per_session_gain_scale": "gains=mean_over_glyphs(means); scales=max(std,.08)",
            "pooled_template": "mean over sessions of standardized means; signed_templates via KRR K_inv",
            "likelihood": "query @ solve(cov, (template*sqrt(w)).T); cov=.6*cov+.4*diag+.03*I",
            "session_None_held_day": "center/scale estimated from unlabeled query recording itself",
            "add_evidence": "other centered; scale to base row-std; base + weight*scaled",
            "posterior": "Sinkhorn-balanced softmax; temperature scales median row-std",
            "windows_legacy": "WINDOWS=[(4,6),(6,8),(8,10),(10,13),(13,17),(17,25)] → 40–250 ms @10ms",
        },
        "exp74_t2_time_bank_score_time": {
            "time_bank": (
                "align(raw,profile) latency soft-shifts ±2 bins; "
                "regular→flattened latency windows; "
                "post→8 centers arange(1,25,3) Gaussian σ=1.65 temporal soft-bin features "
                "shape (G,R,U,8)"
            ),
            "time_components_t2": (
                "per-unit GEVP: signal=between-day aligned cov of means; "
                "within=repeat residual; filt = top-3 gen.eigenvecs * sqrt(clip(λ,.006,2)); "
                "shape (U,8,3)"
            ),
            "score_time": (
                "project days/query through filt → (G,R,U*3); "
                "mean=.75*signed_templates(m)+.25*m; "
                "return x @ solve(c, mean.T); c=.55*c+.45*diag+reg*I"
            ),
            "locked_decode": (
                "corrected_counts locked = .75*q+.25*mean(transfer(prior(fit),q) over orders); "
                "l = view(fit, locked, kernel, None)[2]; "
                "temp = score_time(...); "
                "logits = add_evidence(l, temp, .75); "
                "pred = argmax(posterior(logits,.2) @ U.T)"
            ),
            "shapes": "train fit: 3 sessions × (2408,3,U,feat); held q: (2408,4,U,feat)",
        },
        "exp76_t2_matcher_evidence": {
            "neural_features": "windows (3,7),(7,11),(11,16),(16,23) → 30–70,70–110,110–160,160–230 ms; sqrt(count+.375); shape (G,R,U*4)",
            "Matcher": "per-width Linear→512; LN-GELU-Drop.25-Linear256-GELU-Linear96; L2-normalize",
            "train_matcher": (
                "10 epochs AdamW lr=6e-4 wd=.02; bidirectional CE on 12*qa@qb.T; "
                "hard negatives = top-20 visual ink cosine; draw 2 random repeats/glyph; "
                "assert params>=300k"
            ),
            "evidence": (
                "l = add_evidence(view(fit, corrected_counts(...,'locked'), ...)[2], score_time(...), .75); "
                "neural = query_embed @ gallery_embed.T; "
                "return l, add_evidence(l, neural, α=.15)"
            ),
            "alpha": 0.15,
            "posterior_temp": 0.2,
            "stats": "train-day μ/σ from labeled train sources only; held query uses its OWN unlabeled μ/σ",
        },
        "exp69_contrastive_retrieval": {
            "prepare_stimuli": "KRR kernel on rich glyph features of seen+unseen pixels",
            "episodes": (
                "templates = z-scored mean-over-repeats per train session; "
                "shared=mean(templates); g=.5*templates[j]+.5*shared; "
                "base = posterior(add_evidence(view(...), score_time(...,task t3 weight .35), .35), .36)"
            ),
            "Retriever": "Dropout.15-Linear640-LN-GELU-Drop.25-Linear160; visual Linear(256→160); logits=12*q@t.T",
            "train_model": "LOO-repeat over 3 repeats; mine hard top-12 from base; 6 epochs AdamW 4.5e-4; weighted CE",
            "posterior_mix": "softmax(.85*log(base)+.15*log(other))",
            "T3_shape": "3 train sessions × (2408,3) fit; query = 4th repeat → 7224 eval rows/mouse",
        },
        "exp70_union_reranker": {
            "ranker": (
                "nested LOO-repeat: train inner Retriever on 2 source repeats; "
                "design features on union top-200(base)+top-200(other): "
                "logp_base, logp_other, log_rank_*, gap^2, cosine, gap*agreement, gap*log maxp; "
                "LogisticRegression C=.1 on StandardScaler"
            ),
            "rescore": (
                "blend = softmax(.85*log base + .15*log other); "
                "revised[shortlist] = .5*blend + .5*softmax(LR)*mass"
            ),
            "episodes_reuse": "same as exp69",
        },
        "answers": {
            "a_exp70_episodes_prototypes": (
                "NOT same-session-only. train = 3 fold train_sessions × 3 repeats; "
                "episodes builds per-session templates from remaining repeats AFTER repeat-hold, "
                "then gallery g = 0.5*same_session_template + 0.5*mean_across_train_sessions. "
                "time_bank/view also pools all train sessions."
            ),
            "b_time_bank_vs_matcher_per_day": "see section lodo_identity_scores + cached_fold_metrics",
            "c_uses_test_task1_task3_for_stats": (
                "NO. exp76 μ/σ from train sources + held query's own unlabeled trials only; "
                "exp70 μ/σ from train-session features only. Neither reads test/task1 or test/task3 "
                "(20,540 trials/session) for mean/std/covariance."
            ),
        },
    }


def main():
    t0 = time.time()
    report = {
        "experiment": "EXP94_GM_FAST",
        "ALLOW_KAGGLE_SUBMIT": False,
        "math_spec": math_spec(),
    }
    print("schema...", flush=True)
    schema = {
        "catalog.json": audit_catalog(OFFICIAL / "catalog.json"),
        "pictures.npz": audit_npz(OFFICIAL / "train" / "pictures.npz"),
        "train/mice1/session1.npz": audit_npz(OFFICIAL / "train" / "mice1" / "session1.npz"),
        "test/task1/mice1/session1.npz": audit_npz(OFFICIAL / "test" / "task1" / "mice1" / "session1.npz"),
        "test/task2/mice1/session5.npz": audit_npz(OFFICIAL / "test" / "task2" / "mice1" / "session5.npz"),
        "test/task3/mice1/session1.npz": audit_npz(OFFICIAL / "test" / "task3" / "mice1" / "session1.npz"),
    }
    report["schema"] = schema
    print("ordering+psth...", flush=True)
    report["ordering"] = ordering_audit()
    print("lodo top1...", flush=True)
    report["lodo_identity_scores"] = lodo_identity_scores()
    print("UxU corr...", flush=True)
    report["unit_corr"] = unit_corr_matrix()
    report["wall_s"] = round(time.time() - t0, 2)
    path = OUT / "forensic.json"
    path.write_text(json.dumps(report, indent=2))
    print("wrote", path, "wall_s", report["wall_s"], flush=True)
    return report


if __name__ == "__main__":
    main()
