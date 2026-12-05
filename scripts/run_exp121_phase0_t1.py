#!/usr/bin/env python3
"""EXP121 Phase 0 — Test 4: Task-1 per-mouse refine asymmetry (mice1 WITH_REFINE, mice2 NO_REFINE).
Exact PNG on f4/f5 R=4 + B_R16 (tau_proof scorer), and public 10v10 exact pairwise OCF. CPU, zero training."""
from __future__ import annotations

import json
import os
import sys

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("OMP_NUM_THREADS", "3")
sys.path.insert(0, "/Volumes/pics/kaggle/SiClink/Untitled")
os.chdir("/Volumes/pics/kaggle/SiClink/Untitled")

import numpy as np

import scripts.run_exp105_tl_final as e105
from scripts.exp40_portable import pair_utility_matrix
from siclink.exp121_core.common import MASTER, MICE, ROOT, RUNS, SESSIONS, clean, load_train, log
from siclink.exp120_t1_biosync.score import ExactFoldScorer
from siclink.exp99_t1_cal.audit import posterior as sinkhorn_posterior
from siclink.exp98_truth.common import load_cand_bits
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths
from src.ocf.score import score as ocf_score

assert ALLOW_KAGGLE_SUBMIT is False
READ = ROOT / ".cache_tmp"
TAUS = (0.16, 0.12)
SHIP_R4 = {4: 62.2618564703539, 5: 61.19884220535489}
OUT = RUNS / "exp121_master"
WHICH = [int(x) for x in os.environ.get("MICE_IDX", "1").split(",")]  # default: only mice2 needs the NO_REFINE arm


def l79_stack(fit_raw, query_raw, kernel, ops, refine: bool) -> np.ndarray:
    """Per-session copy of exp105 l79_no_refine / l79_with_refine (returns the 4 session logits, not their mean)."""
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in fit_raw]
    fit = [e105.latency_features(x, p) for x, p in zip(fit_raw, profiles)]
    q = [e105.latency_features(x, p) for x, p in zip(query_raw, profiles)]
    rates, w, _ = e105.estimates(fit, kernel, None)
    model = e105.SpatialEvidence(fit, kernel, ops)
    aux = [model.score(x, i, w[i], True) for i, x in enumerate(q)]
    counts = [x.sum(1) for x in q]
    if refine:
        _, ls = e105.refine_unseen(counts, rates, w, aux, int(q[0].shape[1]), return_logits=True)
    else:
        ls = [e105.add_evidence(e105.gain_ll(c, r, wi), a, 1.5) for c, r, wi, a in zip(counts, rates, w, aux)]
    return np.stack([np.asarray(x, np.float32) for x in ls])


def main():
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    ref = json.loads((RUNS / "exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
    rep = dict(test="T1_per_mouse_refine_asymmetry", cv={}, public={})
    for f in (4, 5):
        z = np.load(READ / f"exp84_v3/cache_decode_f{f}.npz")
        logits, truth, msi, unseen = z["logits"], z["truth"], z["msi"], z["unseen"].astype(np.int64)
        seen = np.setdiff1d(np.arange(2748), unseen)
        assert set(seen.tolist()).isdisjoint(unseen.tolist()) and len(unseen) == 340
        twin = np.load(READ / f"exp85_stage1/L84_f{f}_cpu.npy")
        cen = lambda a: (lambda b: b - b.mean(1, keepdims=True) - b.mean(0) + b.mean())(a.astype(np.float64))
        ratio = np.mean([cen(a).std() for a in logits]) / np.mean([cen(a).std() for a in twin])
        twin = (twin.astype(np.float64) * ratio).astype(np.float32)
        K, ops = e105.make_kern(pix[seen], pix[unseen])
        log(f"f{f} kernel+spatial ops ready")
        published = np.load(RUNS / "exp56_render_transfer/rendered.npz")["published"].reshape(2, 340, 64, 64)[f - 4]
        util = pair_utility_matrix(published, dict(np.load(RUNS / f"exp44_unseen_utility/forest_f{f}.npz", allow_pickle=True)))
        scorer = ExactFoldScorer(f, unseen)
        out = {}
        for m in WHICH:
            mouse = MICE[m]
            cubes = [load_train(mouse, s)[0] for s in SESSIONS]
            fit = [c[seen].astype(np.float32) for c in cubes]
            qry = [c[unseen].astype(np.float32) for c in cubes]
            L = {arm: l79_stack(fit, qry, K, ops, arm == "WITH_REFINE") for arm in ("WITH_REFINE", "NO_REFINE")}
            idx = [i for i in np.flatnonzero(msi[:, 0] == m)]
            assert [int(msi[i, 1]) for i in idx] == [0, 1, 2, 3], msi[idx]
            alpha = ref["selects"]["iso"][mouse]["alpha"]

            def fuse(base, i):
                base = base.astype(np.float64)
                mix = (1 - alpha) * base + alpha * twin[i][np.argsort(truth[i])].astype(np.float64)
                return (mix * (base.std() / (mix.std() + 1e-6))).astype(np.float32)

            cached = [logits[i][np.argsort(truth[i])] for i in idx]  # shipped WITH-refine L79, truth-aligned
            par = [float(np.corrcoef(cached[s].ravel(), L["WITH_REFINE"][s].ravel())[0, 1]) for s in range(4)]
            mx = float(max(np.abs(cached[s] - L["WITH_REFINE"][s]).max() for s in range(4)))
            res = dict(regen_WITH_REFINE_vs_cached_corr=par, regen_vs_cached_maxabs=mx)
            vec = {}
            for arm, src in (("shipped_cached_WITH_REFINE", cached), ("regen_WITH_REFINE", L["WITH_REFINE"]), ("NO_REFINE", L["NO_REFINE"])):
                F = [fuse(src[s], idx[s]) for s in range(4)]
                per = []
                for s in range(4):
                    pred = scorer.decode(F[s], util, TAUS[m], m)
                    scorer.score_pred(pred)
                    per.append(scorer.memo[pred, np.arange(340)].copy())
                p16 = scorer.decode(np.mean(F, 0), util, TAUS[m], m)
                scorer.score_pred(p16)
                vec[arm] = np.concatenate(per)
                res[arm] = dict(R4=float(vec[arm].mean()), B_R16=float(scorer.memo[p16, np.arange(340)].mean()),
                                R4_per_session=[float(x.mean()) for x in per])
                scorer.save()
                log(f"f{f} {mouse} {arm:28s} R4={res[arm]['R4']:.4f} B_R16={res[arm]['B_R16']:.4f}")
            d = vec["NO_REFINE"].reshape(4, 340).mean(0) - vec["shipped_cached_WITH_REFINE"].reshape(4, 340).mean(0)
            res["delta_NO_REFINE_minus_shipped_R4"] = float(d.mean())
            res["z_glyph"] = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-12))
            res["delta_B_R16"] = res["NO_REFINE"]["B_R16"] - res["shipped_cached_WITH_REFINE"]["B_R16"]
            out[mouse] = res
        rep["cv"][f"f{f}"] = out
        (OUT / "phase0_t1.json").write_text(json.dumps(clean(rep), indent=1))
    # ── Public 10v10: split-half self-consistency per (mouse, session) block, exact pairwise OCF of decoded glyphs ──
    cand = load_cand_bits()
    cand = (np.asarray(cand).reshape(340, 64, 64) > 0).astype(np.float32)
    pubz = np.load(READ / "exp85_refit2748_local/public_L79_R20.npz", allow_pickle=True)
    util_pub = pubz["util"].astype(np.float64)
    La = np.load(READ / "exp85_refit2748_local/public_L79_R10a.npy")
    Lb = np.load(READ / "exp85_refit2748_local/public_L79_R10b.npy")
    z105 = np.load(READ / "exp105_t1_paradox/logits_v2.npz")
    for m, mouse in enumerate(MICE):
        r = {}
        for arm in ("WITH_REFINE", "NO_REFINE"):
            ag, oc = [], []
            for s in range(4):
                a = La[m * 4 + s] if arm == "WITH_REFINE" else z105[f"{mouse}_r10a_s{s}"]
                b = Lb[m * 4 + s] if arm == "WITH_REFINE" else z105[f"{mouse}_r10b_s{s}"]
                pa = (sinkhorn_posterior(a.astype(np.float32), TAUS[m]) @ util_pub.T).argmax(1)
                pb = (sinkhorn_posterior(b.astype(np.float32), TAUS[m]) @ util_pub.T).argmax(1)
                ag.append(float((pa == pb).mean() * 100))
                oc.append(float(np.mean(ocf_score(cand[pa], cand[pb], device="cpu"))))
            r[arm] = dict(agree10_pct=float(np.mean(ag)), pair_exact_ocf=float(np.mean(oc)), per_session_ocf=oc)
            log(f"public 10v10 {mouse} {arm:12s} agree={r[arm]['agree10_pct']:.2f}% exact_pair_OCF={r[arm]['pair_exact_ocf']:.3f}")
        r["delta_pair_ocf_NO_minus_WITH"] = r["NO_REFINE"]["pair_exact_ocf"] - r["WITH_REFINE"]["pair_exact_ocf"]
        rep["public"][mouse] = r
    (OUT / "phase0_t1.json").write_text(json.dumps(clean(rep), indent=1))
    print(json.dumps(clean(rep), indent=1))


if __name__ == "__main__":
    main()
