#!/usr/bin/env python3
"""EXP195c — T1 test-time averaging over response-window shifts on the shipped T1 logits.

Tag: per-query, label-free (each query raster is transformed on its own). No model is retrained.

Shipped T1 logits per block (exp149c load_fold / exp85 stage-1 Arm_B_iso): mix of the exp79/exp83 base logits
(L79, frozen: it is cached and cannot be rebuilt from raw spikes here) and the JointTwinV4 forward-model term
L84 = gain-invariant Poisson LL of the query's windowed counts vs the twin's predicted candidate rates
(exp85 twin_ll_cpu). EXP195c rebuilds L84 from a transformed query raster (shift k bins, zero fill; or a
linear time stretch w) with the twin models, rates, reliability, the L84 scale ratio and the per-mouse alpha
all frozen, re-mixes, and averages the final block logits over variants. Decode as shipped:
posterior(L, tau) @ U.T argmax, tau 0.16 / 0.12 per mouse (exp185 `decode`).
Arms: ctrl (k=0 == shipped, asserted), tta_shift3 (k -1..1), tta_shift5 (k -2..2), tta_width (w -1, 0, +1).

Protocol (exp185): inner = fold 0 (exp40 forest utility); select by the worse mouse's gain (maxmin), advance if
mean gain > 0 and worst mouse >= 0. Outer = folds 4 and 5 read for the selected arm (all arms logged), paired
glyph bootstrap z per fold. Rule 1 summary in the report. Exact-hit rate logged per arm.

Usage (siclink-bci venv): python scripts/run_exp195c_t1_window_tta.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import scripts.run_exp149c_t1_shrink as c  # noqa: E402
import scripts.run_exp185_t1_self_train as e185  # noqa: E402
from scripts.exp32_promoted import read_recording  # noqa: E402
from scripts.run_exp192_t2_window_tta import transform  # noqa: E402
from siclink.exp84_forward_v1_twin.v4_data import N_WINDOWS, window_counts  # noqa: E402
from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np  # noqa: E402
from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4  # noqa: E402
from siclink.exp84_forward_v1_twin.v4_train import predict_rates_bag  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402
from siclink.paths import load_paths  # noqa: E402

N = 340
MICE = ("mice1", "mice2")
VARIANTS = {"k0": ("shift", 0), "k-1": ("shift", -1), "k1": ("shift", 1), "k-2": ("shift", -2), "k2": ("shift", 2),
            "w-1": ("width", -1), "w1": ("width", 1)}
ARMS = {"ctrl": ["k0"], "tta_shift3": ["k-1", "k0", "k1"], "tta_shift5": ["k-2", "k-1", "k0", "k1", "k2"],
        "tta_width": ["w-1", "k0", "w1"]}
NEW = [a for a in ARMS if a != "ctrl"]
CACHE_V4 = ROOT / ".cache_tmp/exp84_v4"
CACHE_S1 = ROOT / ".cache_tmp/exp85_stage1"
OUT = ROOT / "runs/exp195c_t1_window_tta"
N_WORKERS = min(int(os.environ.get("N_WORKERS", "3")), 3)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e195c] {msg}", flush=True)


def twin_setup(root):
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    n_units = {}
    for m in MICE:
        e = next(x for x in entries if x["split"] == "train" and x["mouse"] == m and x["session"] == "session1")
        n_units[m] = int(read_recording(root, e)[0].shape[2])
    models = []
    for fi in range(5):
        net = JointTwinV4(n_units, {"mice1": 4, "mice2": 4}, n_windows=N_WINDOWS, width=48)
        net.load_state_dict(torch.load(CACHE_V4 / f"fold{fi}.pt", map_location="cpu", weights_only=False)["state"])
        models.append(net.eval())
    g16 = np.load(CACHE_V4 / "g16_render.npy")
    with np.load(CACHE_S1 / "rel_v4_power05.npz") as z:
        rel = {m: z[m].astype(np.float32) for m in MICE}
    return entries, models, g16, rel


def variant_logits(f, root, entries, models, g16, rel):
    """{variant: {block: canonical (340, 340) shipped-recipe logits}} for fold f."""
    stage1 = json.loads((ROOT / "runs/exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
    with np.load(ROOT / f".cache_tmp/exp84_v3/cache_decode_f{f}.npz") as z:
        logits, truth, msi, unseen = (z[k] for k in ("logits", "truth", "msi", "unseen"))
    twin0 = np.load(CACHE_S1 / f"L84_f{f}_cpu.npy")
    ratio = np.mean([c.centered(a).std() for a in logits]) / np.mean([c.centered(a).std() for a in twin0])
    out = {v: {} for v in VARIANTS}
    for b, (mi, si) in enumerate(msi):
        mouse = MICE[int(mi)]
        e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{si + 1}")
        raw = read_recording(root, e)[0]
        raw_g = raw.mean(1)[unseen[truth[b]]].astype(np.float32)          # (340 queries, U, T), as query_counts_for_bundle
        del raw
        with torch.no_grad():
            rates = predict_rates_bag(models, g16[unseen], mouse, int(si), torch.device("cpu"))
        base = logits[b].astype("d")
        alpha = stage1["selects"]["iso"][mouse]["alpha"]
        order = np.argsort(truth[b])
        for name, (kind, k) in VARIANTS.items():
            L84 = gain_invariant_poisson_ll_np(window_counts(transform(raw_g[:, None], kind, k)[:, 0]), rates, rel[mouse]).astype(np.float32)
            if name == "k0":
                np.testing.assert_allclose(L84, twin0[b], rtol=1e-4, atol=1e-3)
                L84 = twin0[b]
            twin = (L84.astype("d") * ratio).astype("f")
            combined = ((1 - alpha) * base + alpha * twin.astype("d")).astype("f").astype("d")
            mix = (combined * (base.std() / (combined.std() + 1e-6))).astype("f")
            out[name][b] = mix[order]
    return out, msi


def run_fold(f, cp, setup):
    root = load_paths().official
    fd = c.load_fold(f, e185.FORESTS[f])
    U = fd["U"]
    V, msi = variant_logits(f, root, *setup)
    mouse_of = {b: int(msi[b, 0]) for b in range(8)}
    taus = {b: e185.SHIPPED_TAU[mouse_of[b]] for b in range(8)}
    for b, (m, L) in enumerate(fd["blocks"]):
        np.testing.assert_array_equal(V["k0"][b], L)                     # k=0 == shipped block logits
    memo = [np.full((N, N), np.nan) for _ in range(2)]
    res, sc, hit, vhit = {}, {}, {}, {}
    for name in VARIANTS:
        vhit[name] = {MICE[m]: float(np.mean([(e185.decode(V[name][b], U, taus[b])[1] == np.arange(N)).mean()
                                               for b in range(8) if mouse_of[b] == m])) for m in range(2)}
    for arm, vs in ARMS.items():
        Ls = {b: np.mean([V[v][b] for v in vs], 0).astype(np.float32) for b in range(8)}
        sc[arm] = e185.score(fd, Ls, mouse_of, U, taus, cp, memo)
        hit[arm] = {MICE[m]: float(np.mean([(e185.decode(Ls[b], U, taus[b])[1] == np.arange(N)).mean()
                                             for b in range(8) if mouse_of[b] == m])) for m in range(2)}
    for arm in NEW:
        r = {}
        for m in range(2):
            bb = [b for b in range(8) if mouse_of[b] == m]
            a1, a0 = np.mean([sc[arm][b] for b in bb], 0), np.mean([sc["ctrl"][b] for b in bb], 0)
            r[MICE[m]] = dict(base=float(a0.mean()), cand=float(a1.mean()), gain=float((a1 - a0).mean()),
                              **paired_sample_bootstrap_z(a1, a0, seed=195))
        a1 = np.mean([sc[arm][b] for b in range(8)], 0)
        a0 = np.mean([sc["ctrl"][b] for b in range(8)], 0)
        r["fold"] = dict(base=float(a0.mean()), cand=float(a1.mean()), gain=float((a1 - a0).mean()),
                         **paired_sample_bootstrap_z(a1, a0, seed=195))
        res[arm] = r
    log(f"f{f}: " + "; ".join(f"{a} fold {res[a]['fold']['gain']:+.3f} z {res[a]['fold'].get('z', 0):.2f} "
                              f"m1 {res[a]['mice1']['gain']:+.3f} m2 {res[a]['mice2']['gain']:+.3f}" for a in NEW)
        + f" | ctrl {res[NEW[0]]['fold']['base']:.3f} | hit " + " ".join(f"{a} {hit[a]}" for a in ARMS))
    log(f"f{f} single-variant hit: {vhit}")
    return dict(vs_ctrl=res, hit=hit, variant_hit=vhit)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    setup = twin_setup(load_paths().official)
    rep = {"experiment": "EXP195C_T1_WINDOW_TTA", "arms": ARMS, "variants": VARIANTS, "taus": e185.SHIPPED_TAU,
           "ALLOW_KAGGLE_SUBMIT": False}
    cp = ProcessPoolExecutor(max_workers=N_WORKERS)
    try:
        r0 = run_fold(0, cp, setup)
        rep["inner_f0"] = r0
        key = lambda a: (min(r0["vs_ctrl"][a]["mice1"]["gain"], r0["vs_ctrl"][a]["mice2"]["gain"]), r0["vs_ctrl"][a]["fold"]["gain"])
        sel = max(NEW, key=key)
        advance = r0["vs_ctrl"][sel]["fold"]["gain"] > 0 and key(sel)[0] >= 0
        rep.update(selected=sel, advance=advance)
        log(f"inner selected {sel} advance={advance}")
        rep["outer"] = {f"f{f}": run_fold(f, cp, setup) for f in (4, 5)}
    finally:
        cp.shutdown(wait=True)
    o = [rep["outer"][f"f{f}"]["vs_ctrl"][sel] for f in (4, 5)]
    pooled = float(np.mean([x["fold"]["gain"] for x in o]))
    worst = min(x[m]["gain"] for x in o for m in MICE)
    rep["rule1"] = dict(pooled_outer=pooled, worst_mouse=worst, z=[x["fold"].get("z") for x in o],
                        inner_gain=r0["vs_ctrl"][sel]["fold"]["gain"])
    rep["verdict"] = ("KILL_INNER" if not advance else
                      "PASS" if pooled > 0 and worst >= -0.5 and all(x["fold"]["gain"] > 0 for x in o) else
                      "KILL_OUTER")
    rep["wall_min"] = round((time.time() - t0) / 60, 1)
    (OUT / "REPORT.json").write_text(json.dumps(rep, indent=1, default=float))
    log(f"verdict {rep['verdict']} selected {sel} outer pooled {pooled:+.3f} worst mouse {worst:+.3f} ({rep['wall_min']} min)")


if __name__ == "__main__":
    main()
