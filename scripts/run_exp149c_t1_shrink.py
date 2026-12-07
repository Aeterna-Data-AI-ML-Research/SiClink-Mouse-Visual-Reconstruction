#!/usr/bin/env python3
"""EXP149c — T1 utility-shrinkage test (locked protocol, fold-0-only inner stage).

Setting: PER-BLOCK decode, as shipped (each of the 8 blocks decoded on its own).
Decode: choice = argmax( posterior(L, 0.22) @ U_lambda.T ), with
    U_lambda = (1 - lambda) * U + lambda * 100 * I
Grid: lambda in {0, 0.05, 0.10, 0.20}. Logits are Arm_B_iso (exp99.load mix, alpha from
REPORT_stage1 iso). Scoring is exact OCF (src.ocf.score via exp99.audit.exact).

Protocol (EXP149 closure, plus the user-approved deviation):
- Inner: fold 0 only, exp40 forest_f0 utility (folds 1-3 lack decode caches and L84 twins).
  lambda* = argmax of mean gain over lambda=0; if lambda* = 0 -> KILL, no outer read.
- Outer: folds 4 and 5 with lambda* only, exp44 forests (as shipped).
- Pass: per-fold mean gain >= +0.30 AND each mouse gain >= -0.15 on both outer folds.

Preflights (must pass before any selection):
- rebuilt fold-4 renders == rendered.npz (0 mismatches)
- lambda=0 per-block mouse means reproduce the stage-1 Arm_B_iso references within 0.5 OCF
  (f4 and f5 with exp44 forests). Fold 0 is reported but not gated (its stage-1 utility source is unknown).

ALLOW_KAGGLE_SUBMIT=False. Artifacts -> runs/exp149c_t1_shrink/REPORT.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import numpy as np

from siclink.paths import ALLOW_KAGGLE_SUBMIT
from siclink.exp99_t1_cal.audit import centered, exact, hi_res, posterior
from scripts.exp40_portable import pair_utility_matrix
from scripts.exp79_font_raster import published as render_published

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp149c_t1_shrink"
OUT.mkdir(parents=True, exist_ok=True)
LAMBDAS = (0.0, 0.05, 0.10, 0.20)
TAU = 0.22
MICE = ("mice1", "mice2")
PASS_FOLD = 0.30
PASS_MOUSE = -0.15
STAGE1_ARM_B_ISO = {  # per-block mouse OCF from runs/exp85_v4_audit/stage1/REPORT_stage1.json
    4: {"mice1": 72.24873755592242, "mice2": 49.20215103292317},
    5: {"mice1": 71.49701657622174, "mice2": 48.77592639683795},
    0: {"mice1": 62.46271650095523, "mice2": 42.606886605133894},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|exp149c] {msg}", flush=True)


def load_fold(f: int, forest_dir: str):
    """Arm_B_iso per-block logits in canonical glyph order, plus utility, pixels, GT images."""
    stage1 = json.loads((ROOT / "runs/exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
    with np.load(ROOT / f".cache_tmp/exp84_v3/cache_decode_f{f}.npz") as z:
        logits, truth, msi, unseen = (z[k] for k in ("logits", "truth", "msi", "unseen"))
    twin = np.load(ROOT / f".cache_tmp/exp85_stage1/L84_f{f}_cpu.npy")
    ratio = np.mean([centered(a).std() for a in logits]) / np.mean([centered(a).std() for a in twin])
    twin = (twin.astype("d") * ratio).astype("f")
    blocks = []
    for i, (m, _) in enumerate(msi):
        base = logits[i].astype("d")
        alpha = stage1["selects"]["iso"][MICE[m]]["alpha"]
        combined = ((1 - alpha) * base + alpha * twin[i].astype("d")).astype("f").astype("d")
        mix = (combined * (base.std() / (combined.std() + 1e-6))).astype("f")
        # rows are queries; reorder rows so row k is the glyph whose truth is k
        canon = mix[np.argsort(truth[i])]
        blocks.append((int(m), canon))

    images = np.load(ROOT / "data/official_dataset/train/pictures.npz")["images"][unseen]
    codes = np.load(ROOT / "runs/exp56_render_transfer/mapping.npz")["code"][unseen]
    pix = hi_res(codes)

    if f == 0:
        published = render_published(codes).astype(np.uint8)
    else:
        pub_all = np.load(ROOT / "runs/exp56_render_transfer/rendered.npz")["published"].reshape(2, 340, 64, 64)
        published = pub_all[f - 4]
    with np.load(ROOT / f"runs/{forest_dir}/forest_f{f}.npz") as forest:
        U = np.asarray(pair_utility_matrix(published, dict(forest)), np.float64)
    return {"blocks": blocks, "U": U, "pix": pix, "imgs": images}


def shrink(U: np.ndarray, lam: float) -> np.ndarray:
    return (1.0 - lam) * U + lam * 100.0 * np.eye(U.shape[0])


def score_fold(fd, lam: float, cp, memo_by_mouse):
    """Per-block exact OCF, averaged over each mouse's four blocks."""
    U = shrink(fd["U"], lam)
    labels = np.arange(340)
    per_mouse = {m: [] for m in MICE}
    for m, L in fd["blocks"]:
        picks = (posterior(L, TAU) @ U.T).argmax(1)
        s = exact([picks], labels, fd["pix"], fd["imgs"], memo_by_mouse[m], cp).mean()
        per_mouse[MICE[m]].append(float(s))
    out = {k: float(np.mean(v)) for k, v in per_mouse.items()}
    out["fold_mean"] = float((out["mice1"] + out["mice2"]) / 2)
    return out


def preflight_published() -> dict:
    """Rebuild fold-4 renders from codes and compare with rendered.npz."""
    pub_all = np.load(ROOT / "runs/exp56_render_transfer/rendered.npz")["published"].reshape(2, 340, 64, 64)
    with np.load(ROOT / ".cache_tmp/exp84_v3/cache_decode_f4.npz") as z:
        unseen4 = z["unseen"]
    mapping = np.load(ROOT / "runs/exp56_render_transfer/mapping.npz")["code"]
    rebuilt = render_published(mapping[unseen4]).astype(np.uint8)
    mism = int((rebuilt != pub_all[0]).any((1, 2)).sum())
    return {"rebuilt_vs_rendered_fold4_mismatches": mism, "pass": mism == 0}


def main() -> dict:
    t0 = time.time()
    pre = preflight_published()
    log(f"published preflight: {pre}")
    if not pre["pass"]:
        raise SystemExit("published preflight failed")

    cp = ProcessPoolExecutor(max_workers=4)
    results = {"inner": {}, "outer": {}, "preflight_lambda0": {}}
    verdict = None
    try:
        # ---- preflight: lambda=0 on folds 4 and 5 must reproduce stage-1 Arm_B_iso
        pre_ok = True
        for f in (4, 5):
            fd = load_fold(f, "exp44_unseen_utility")
            memo = [np.full((340, 340), np.nan) for _ in range(2)]
            base = score_fold(fd, 0.0, cp, memo)
            ref = STAGE1_ARM_B_ISO[f]
            err = {k: base[k] - ref[k] for k in MICE}
            ok = all(abs(v) <= 0.5 for v in err.values())
            pre_ok = pre_ok and ok
            results["preflight_lambda0"][f"f{f}"] = {"observed": base, "stage1": ref, "err": err, "pass": ok}
            log(f"preflight f{f} lam=0: mice1={base['mice1']:.3f} (ref {ref['mice1']:.3f}) "
                f"mice2={base['mice2']:.3f} (ref {ref['mice2']:.3f}) pass={ok}")
        if not pre_ok:
            verdict = "PREFLIGHT_FAIL"
            log("lambda=0 does not reproduce stage-1 per-block references -> stop")
        else:
            # ---- inner: fold 0, exp40 forest
            fd0 = load_fold(0, "exp40_expected_utility")
            memo0 = [np.full((340, 340), np.nan) for _ in range(2)]
            inner = {}
            for lam in LAMBDAS:
                inner[str(lam)] = score_fold(fd0, lam, cp, memo0)
                log(f"inner f0 lam={lam}: mice1={inner[str(lam)]['mice1']:.3f} "
                    f"mice2={inner[str(lam)]['mice2']:.3f} mean={inner[str(lam)]['fold_mean']:.3f}")
            gains0 = {k: v["fold_mean"] - inner["0.0"]["fold_mean"] for k, v in inner.items()}
            best = max(gains0, key=lambda k: gains0[k])
            lam_star = float(best) if gains0[best] > 0 else 0.0
            results["inner"] = {"per_lambda": inner, "gain_vs_0": gains0, "lambda_star": lam_star}
            log(f"inner gains={gains0} lambda*={lam_star}")

            if lam_star == 0.0:
                verdict = "KILL_INNER"
                log("lambda*=0 -> KILL before any outer read")
            else:
                # ---- outer: folds 4 and 5, exp44 forests
                for f in (4, 5):
                    fd = load_fold(f, "exp44_unseen_utility")
                    memo = [np.full((340, 340), np.nan) for _ in range(2)]
                    base = score_fold(fd, 0.0, cp, memo)
                    shr = score_fold(fd, lam_star, cp, memo)
                    gain = {k: shr[k] - base[k] for k in ("mice1", "mice2", "fold_mean")}
                    ok = gain["fold_mean"] >= PASS_FOLD and gain["mice1"] >= PASS_MOUSE and gain["mice2"] >= PASS_MOUSE
                    results["outer"][f"f{f}"] = {"lambda0": base, "lambda_star": shr, "gain": gain, "pass": bool(ok)}
                    log(f"outer f{f}: base={base['fold_mean']:.3f} shrink={shr['fold_mean']:.3f} "
                        f"gain={gain['fold_mean']:+.3f} mice1={gain['mice1']:+.3f} mice2={gain['mice2']:+.3f} pass={ok}")
                verdict = "PASS_BOTH" if all(v["pass"] for v in results["outer"].values()) else "KILL_OUTER"
    finally:
        cp.shutdown(wait=True)

    report = {
        "experiment": "EXP149c_T1_SHRINK",
        "ALLOW_KAGGLE_SUBMIT": False,
        "setting": "per-block decode (shipped), not pooled",
        "protocol": {
            "lambdas": LAMBDAS, "tau": TAU, "inner_folds": [0], "outer_folds": [4, 5],
            "inner_utility": "exp40_expected_utility forest_f0 (deviation, user-approved)",
            "outer_utility": "exp44_unseen_utility forests (as shipped)",
            "pass_rule": {"per_fold_mean_min": PASS_FOLD, "per_mouse_min": PASS_MOUSE},
        },
        "preflight_published": pre,
        "preflight_lambda0": results["preflight_lambda0"],
        "inner": results["inner"],
        "outer": results["outer"],
        "verdict": verdict,
        "wall_s": time.time() - t0,
    }
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"VERDICT={verdict} wall={report['wall_s']:.1f}s")
    return report


if __name__ == "__main__":
    main()
