#!/usr/bin/env python3
"""Deep ML / neuroscience / structural audit (read-only)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import (
    SAMPLE_RATE_HZ,
    WINDOW_SAMPLES,
    apply_vst,
    count_matrix,
    iter_blocks,
    load_pictures,
)
from siclink.metrics import eval_ocf_uint8
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False


def audit_target_bijection(root: Path) -> dict:
    blocks = iter_blocks(root, split="train")
    pics = load_pictures(root)
    n_g = len(pics)
    per_block = {}
    all_ok = True
    shared_ids = None
    for b in blocks:
        assert b.targets is not None
        bc = np.bincount(b.targets, minlength=n_g)
        per_block[f"{b.mouse}/{b.session}"] = {
            "min": int(bc.min()),
            "max": int(bc.max()),
            "mean": float(bc.mean()),
            "n_nonzero": int((bc > 0).sum()),
            "strictly_4": bool(np.all(bc == 4)) if n_g >= 2748 else bool(np.all(bc[bc > 0] == bc[bc > 0][0]) if bc.max() else True),
            "unique_targets": int(len(np.unique(b.targets))),
        }
        if n_g >= 2748 and not np.all(bc == 4):
            all_ok = False
        ids = set(int(x) for x in np.unique(b.targets))
        shared_ids = ids if shared_ids is None else (shared_ids & ids)
    # mice share target space?
    by_mouse = defaultdict(set)
    for b in blocks:
        by_mouse[b.mouse].update(int(x) for x in np.unique(b.targets))
    mice = sorted(by_mouse)
    inter = set.intersection(*(by_mouse[m] for m in mice)) if mice else set()
    return {
        "n_pictures": n_g,
        "per_block": per_block,
        "all_blocks_strictly_4": all_ok if n_g >= 2748 else None,
        "shared_target_ids_across_all_blocks": len(shared_ids or []),
        "mice_intersection_targets": len(inter),
        "mice_target_counts": {m: len(v) for m, v in by_mouse.items()},
        "implication": (
            "Each train block is a 2748×4 closed set; task2/task3 use 2748 samples/block. "
            "Public LB uses all 30200 test samples (no private holdout)."
        ),
    }


def audit_poisson_and_vst(root: Path, max_blocks: int = 2) -> dict:
    blocks = iter_blocks(root, split="train")[:max_blocks]
    out = {}
    for b in blocks:
        key = f"{b.mouse}/{b.session}"
        row = {"n_units": b.n_units}
        for bin_ms in (1, 2, 5, 10, 25):
            # integer counts WITHOUT averaging first sample's trials aggregated via count_matrix binary=False average
            # Use non-averaged by reconstructing: count_matrix averages; for clipping stats use per-bin before avg
            # Approximate with average_trials=False then divide? average_trials=False keeps sum over trials.
            raw_sum = count_matrix(b, bin_ms=bin_ms, binary=False, average_trials=False)
            ntr = b.n_trials_per_sample().astype(np.float32)[:, None]
            raw = raw_sum / np.maximum(ntr, 1.0)
            # active bins with count>=2 on the SUM over trials / then per-trial equivalent: use sum/ntr
            # Better: fraction of (sample,unit,bin) with integer count >=2 before averaging
            cube_sum = raw_sum.reshape(len(b), b.n_units, -1)
            frac_ge2 = float((cube_sum >= 2).mean())
            # Fano on unit mean rates across samples
            unit_means = raw.reshape(len(b), b.n_units, -1).mean(axis=2)  # (S,U)
            # mean rate Hz approx
            hz = unit_means.mean(0) * (1000.0 / bin_ms)
            # Fano of counts across samples for each unit (using sum counts)
            fano = []
            for u in range(b.n_units):
                c = cube_sum[:, u, :].sum(axis=1)  # total counts per sample
                mu = c.mean()
                fano.append(float(c.var() / mu) if mu > 1e-8 else float("nan"))
            # skewness reduction
            flat = cube_sum.ravel().astype(np.float64)
            flat = flat[flat > 0][:200000] if flat.size else flat

            def _skew(x):
                x = np.asarray(x, dtype=np.float64)
                if len(x) < 3:
                    return float("nan")
                m = x.mean()
                s = x.std()
                return float((((x - m) / (s + 1e-12)) ** 3).mean())

            ans = apply_vst(cube_sum, "anscombe").ravel()
            ans = ans[cube_sum.ravel() > 0][:200000] if ans.size else ans
            logv = apply_vst(cube_sum, "log1p").ravel()
            logv = logv[cube_sum.ravel() > 0][:200000]
            row[f"bin{bin_ms}"] = {
                "frac_bins_count_ge2": frac_ge2,
                "mean_unit_hz": float(np.nanmean(hz)),
                "median_fano": float(np.nanmedian(fano)),
                "skew_raw_pos": _skew(flat),
                "skew_anscombe_pos": _skew(ans),
                "skew_log1p_pos": _skew(logv),
            }
        # binary clipping note from dataloader
        row["dataloader_bin_ms_is_binary_presence"] = True
        row["count_spikes_is_integer_then_trial_average"] = True
        out[key] = row
    return out


def audit_snr_noise(root: Path, max_blocks: int = 2) -> dict:
    blocks = iter_blocks(root, split="train")[:max_blocks]
    pics = load_pictures(root)
    out = {}
    for b in blocks:
        if b.targets is None:
            continue
        # mean rate per sample (bin_ms=10 anscombe optional raw)
        rates = count_matrix(b, bin_ms=10, binary=False, average_trials=True)
        rates_u = rates.reshape(len(b), b.n_units, -1).mean(axis=2)  # (S,U)
        # group by target
        by_t = defaultdict(list)
        for i, t in enumerate(b.targets):
            by_t[int(t)].append(rates_u[i])
        # only targets with >=2 repeats
        sig_vars = []
        noise_vars = []
        snr = []
        residuals = []
        means = []
        for t, lst in by_t.items():
            if len(lst) < 2:
                continue
            arr = np.stack(lst, axis=0)  # (R,U)
            mu = arr.mean(0)
            means.append(mu)
            noise = arr.var(0, ddof=1)
            noise_vars.append(noise)
            residuals.append(arr - mu)
        if len(means) < 2:
            out[f"{b.mouse}/{b.session}"] = {"note": "insufficient repeats"}
            continue
        M = np.stack(means, axis=0)  # (G,U)
        sig = M.var(0)
        noise = np.mean(np.stack(noise_vars, axis=0), axis=0)
        snr_u = sig / (noise + 1e-12)
        R = np.concatenate(residuals, axis=0)  # (N,U)
        # noise corr eigenvalues (correlation of residuals)
        Rc = R - R.mean(0, keepdims=True)
        # subsample columns if needed
        cov = (Rc.T @ Rc) / max(len(Rc) - 1, 1)
        d = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
        corr = cov / (d[:, None] * d[None, :])
        evals = np.linalg.eigvalsh(corr)
        out[f"{b.mouse}/{b.session}"] = {
            "snr_mean": float(snr_u.mean()),
            "snr_median": float(np.median(snr_u)),
            "snr_p10": float(np.quantile(snr_u, 0.1)),
            "snr_p90": float(np.quantile(snr_u, 0.9)),
            "noise_corr_eval_max": float(evals.max()),
            "noise_corr_eval_mean": float(evals.mean()),
            "frac_eval_gt_1": float((evals > 1.0).mean()),
            "n_glyphs_used": int(len(means)),
        }
    return out


def audit_psth_latency(root: Path, max_blocks: int = 4) -> dict:
    out = {}
    for b in iter_blocks(root, split="train")[:max_blocks]:
        # population PSTH from raw spike_samples
        if len(b.spike_samples) == 0:
            continue
        # histogram at 1 ms
        bins = np.arange(0, WINDOW_SAMPLES + 30, 30)  # 1ms
        hist, _ = np.histogram(b.spike_samples, bins=bins)
        # normalize by n_trials_total * n_units
        n_trials = int(np.diff(b.group_ptr).sum())
        rate = hist / max(n_trials * b.n_units, 1) * SAMPLE_RATE_HZ  # Hz-ish per unit avg
        base = rate[:20].mean()
        thr = base + 2 * (rate[:20].std() + 1e-9)
        onset_idx = np.where(rate > thr)[0]
        onset = int(onset_idx[0]) if len(onset_idx) else None
        peak = int(np.argmax(rate))
        # offset: last time above thr after peak
        after = np.where(rate[peak:] < thr)[0]
        offset = int(peak + after[0]) if len(after) else None
        out[f"{b.mouse}/{b.session}"] = {
            "onset_ms": onset,
            "peak_ms": peak,
            "offset_ms": offset,
            "peak_rate": float(rate[peak]),
        }
    return out


def audit_sample_id_timeline(root: Path) -> dict:
    # parse sample_ids for numeric suffixes / ordering cues
    info = {}
    for split, task in (("train", "train"), ("test", "task1"), ("test", "task2"), ("test", "task3")):
        blocks = iter_blocks(root, split=split, task=None if split == "train" else task)
        if not blocks:
            continue
        b = blocks[0]
        ids = [str(x) for x in b.sample_ids[: min(20, len(b))]]
        info[f"{split}/{task}/{b.mouse}/{b.session}"] = {
            "example_ids": ids[:5],
            "n": len(b),
        }
        # population rate autocorrelation along sample order
        rates = count_matrix(b, bin_ms=25, binary=False, average_trials=True).sum(axis=1)
        rates = rates - rates.mean()
        if len(rates) > 40:
            ac = []
            for lag in range(1, 21):
                ac.append(float(np.corrcoef(rates[:-lag], rates[lag:])[0, 1]))
            info[f"{split}/{task}/{b.mouse}/{b.session}"]["pop_rate_acf_lag1_20"] = ac
    return info


def audit_cross_day(root: Path) -> dict:
    train_blocks = {f"{b.mouse}/{b.session}": b for b in iter_blocks(root, split="train")}
    t2 = iter_blocks(root, split="test", task="task2")
    out = {}
    for b5 in t2:
        mouse = b5.mouse
        # compare unit mean rates session1-4 vs session5
        means = {}
        for sess in (f"session{i}" for i in range(1, 5)):
            key = f"{mouse}/{sess}"
            if key not in train_blocks:
                continue
            r = count_matrix(train_blocks[key], bin_ms=10, binary=False, average_trials=True)
            means[sess] = r.reshape(len(train_blocks[key]), train_blocks[key].n_units, -1).mean(axis=(0, 2))
        r5 = count_matrix(b5, bin_ms=10, binary=False, average_trials=True)
        means["session5"] = r5.reshape(len(b5), b5.n_units, -1).mean(axis=(0, 2))
        if len(means) < 2:
            continue
        sessions = sorted(means.keys())
        U = min(len(means[s]) for s in sessions)
        mat = np.zeros((len(sessions), len(sessions)))
        for i, a in enumerate(sessions):
            for j, bb in enumerate(sessions):
                mat[i, j] = float(np.corrcoef(means[a][:U], means[bb][:U])[0, 1])
        dead = {s: float((means[s][:U] < 0.1 / 100.0).mean()) for s in sessions}  # rough
        # Hz approx already in rate * (1000/10); treat threshold 0.1Hz on converted
        dead_hz = {}
        for s in sessions:
            hz = means[s][:U] * (1000.0 / 10.0)
            dead_hz[s] = float((hz < 0.1).mean())
        # CORAL-ish frechet on rates
        ref = np.stack([means[s][:U] for s in sessions if s != "session5"], axis=0)
        s5 = means["session5"][:U]
        # z-score recovery
        ref_mu, ref_sd = ref.mean(0), ref.std(0) + 1e-8
        raw_corr = float(np.mean([np.corrcoef(s5, means[s][:U])[0, 1] for s in sessions if s != "session5"]))
        s5z = (s5 - s5.mean()) / (s5.std() + 1e-8)
        refz = (ref - ref.mean(1, keepdims=True)) / (ref.std(1, keepdims=True) + 1e-8)
        z_corr = float(np.mean([np.corrcoef(s5z, refz[i])[0, 1] for i in range(len(refz))]))
        out[mouse] = {
            "sessions": sessions,
            "corr_matrix": mat.tolist(),
            "dead_frac_lt_0.1Hz": dead_hz,
            "corr_s5_vs_train_raw": raw_corr,
            "corr_s5_vs_train_zscore": z_corr,
        }
    return out


def audit_ocf_and_glyphs(root: Path) -> dict:
    pics = load_pictures(root)
    uniq, counts = np.unique(pics, return_counts=True)
    ink = (pics >= 128).mean(axis=(1, 2))
    # active bbox
    mask = pics.mean(0) >= 128
    rows = np.where(mask.any(1))[0]
    cols = np.where(mask.any(0))[0]
    bbox = [int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1] if len(rows) and len(cols) else None
    # SVD energy
    x = pics.reshape(len(pics), -1).astype(np.float32)
    x = x - x.mean(0, keepdims=True)
    # randomized via eig of gram if N small else of cov on subsample
    n = len(pics)
    if n <= 512:
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        ev = s ** 2
    else:
        # PCA on sample
        rng = np.random.default_rng(0)
        idx = rng.choice(n, size=512, replace=False)
        u, s, vt = np.linalg.svd(x[idx], full_matrices=False)
        ev = s ** 2
    ev = ev / ev.sum()
    cdf = np.cumsum(ev)

    def rank_at(p):
        return int(np.searchsorted(cdf, p) + 1)

    # pairwise OCF floors
    rng = np.random.default_rng(0)
    n_pair = min(32, len(pics))
    a = rng.choice(len(pics), size=n_pair, replace=False)
    b = rng.choice(len(pics), size=n_pair, replace=False)
    scores_rand = eval_ocf_uint8(pics[a], pics[b], device="cpu")
    scores_self = eval_ocf_uint8(pics[a], pics[a], device="cpu")
    black = np.zeros_like(pics[a])
    scores_black = eval_ocf_uint8(black, pics[a], device="cpu")
    mean_img = pics.mean(0)
    mean_u8 = np.clip(mean_img, 0, 255).astype(np.uint8)
    scores_mean = eval_ocf_uint8(np.stack([mean_u8] * n_pair), pics[a], device="cpu")

    return {
        "unique_pixel_levels": int(len(uniq)),
        "strict_binary_0_255": bool(set(int(x) for x in uniq).issubset({0, 255})),
        "ink_frac_mean": float(ink.mean()),
        "active_bbox_r0_r1_c0_c1": bbox,
        "svd_rank_90": rank_at(0.90),
        "svd_rank_95": rank_at(0.95),
        "svd_rank_99": rank_at(0.99),
        "ocf_self_mean": float(scores_self.mean()),
        "ocf_random_pair_mean": float(scores_rand.mean()),
        "ocf_black_mean": float(scores_black.mean()),
        "ocf_mean_glyph_mean": float(scores_mean.mean()),
        "ocf_notes": (
            "Official score(): pred float[0,1], ref binary {0,1} at threshold 128; "
            "CPU ocf_native allows small rigid+warp alignment; not differentiable end-to-end."
        ),
        "ddpm_audit": {
            "bin_ms": 50,
            "features": "count_spikes integer counts averaged over trials; log1p in encoder",
            "mouse_session": "per (mouse,session) models for task1/3; across_sessions pool for task2",
            "val_split": "picture-grouped 10% holdout",
            "loss": "DDPM velocity / noise prediction (diffusers), NOT OCF",
            "flaws": [
                "50ms bins discard fine V1 latency structure",
                "binary clipping avoided in counts but still coarse",
                "MSE/diffusion loss ≠ OCF stroke fidelity",
                "no explicit cross-day alignment for session5",
                "no trial-count temperature / MBR decoding",
            ],
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--official", action="store_true")
    args = ap.parse_args()
    if not args.demo and not args.official:
        args.demo = True
    paths = load_paths(ROOT)
    report = {"allow_kaggle_submit": False, "runs": {}}
    roots = []
    if args.demo:
        roots.append(("demo", paths.demo, 2))
    if args.official:
        roots.append(("official", paths.official, 2))
    for name, root, max_b in roots:
        print(f"auditing {name}...")
        report["runs"][name] = {
            "target_bijection": audit_target_bijection(root),
            "poisson_vst": audit_poisson_and_vst(root, max_blocks=max_b),
            "psth_latency": audit_psth_latency(root, max_blocks=min(4, max_b + 2)),
            "snr_noise": audit_snr_noise(root, max_blocks=max_b),
            "sample_id_timeline": audit_sample_id_timeline(root),
            "cross_day": audit_cross_day(root),
            "ocf_glyphs": audit_ocf_and_glyphs(root),
        }
    out = paths.reports / "deep_audit_metrics.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
