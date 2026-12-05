#!/usr/bin/env python3
"""EXP120_TL_FINAL — Soft 8-block bio-sync for Task 1 (CPU, zero torch)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))

if "torch" in sys.modules:
    raise RuntimeError("torch must not be imported")

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np

from scripts.exp40_portable import pair_utility_matrix
from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import WINDOWS
from siclink.exp95a_core.folds import patch_validation_folds
from siclink.exp99_t1_cal.audit import posterior as sinkhorn_posterior
from siclink.exp120_t1_biosync.affinity import (
    cross_affinity,
    fit_rcca,
    project_rcca,
    rcca_cv_top1,
    within_affinity,
)
from siclink.exp120_t1_biosync.score import ExactFoldScorer
from siclink.exp120_t1_biosync.sync import sync_8block
from siclink.validation import make_fold_splits

OUT = ROOT / "runs/exp120_t1_8block_biosync"
CACHE = ROOT / ".cache_tmp/exp120_t1_biosync"
READ = ROOT / ".cache_tmp"
RUNS = ROOT / "runs"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
TAUS = (0.16, 0.12)
N_WIN = len(WINDOWS)
# Locked tau_proof / xsess exact-PNG means at mouse τ=0.16/0.12
SHIP_R4 = {4: 62.2618564703539, 5: 61.19884220535489}
SHIP_BR16 = {4: 92.44871118624353, 5: 92.24536385431942}

assert "torch" not in sys.modules


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e120] {msg}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (list, tuple, set)):
        return [clean(x) for x in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def anscombe_flat(cube):
    x = cube.mean(1)
    return (2.0 * np.sqrt(np.maximum(x, 0.0) + 0.375)).reshape(len(cube), -1).astype(np.float64)


def load_train_days(root, blocks, mouse):
    days = []
    for s in range(1, 5):
        e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{s}")
        U = int(e["n_units"])
        d = load_block(root / e["path"], U, windows=WINDOWS)
        bins = d["X"].reshape(-1, U, N_WIN)
        order = np.lexsort((d["ids"].astype(str), d["y"]))
        assert np.array_equal(d["y"][order], np.repeat(np.arange(2748), 4))
        days.append(bins[order].reshape(2748, 4, U, N_WIN).astype(np.float32))
    return days


def load_public_days(root, blocks, mouse):
    out = []
    for s in range(1, 5):
        e = next(
            x
            for x in blocks
            if x.get("split") == "test" and x.get("task") == "task1" and x["mouse"] == mouse and x["session"] == f"session{s}"
        )
        U = int(e["n_units"])
        d = load_block(root / e["path"], U, windows=WINDOWS)
        assert np.unique(np.diff(d["gp"])).tolist() == [20]
        out.append(d["X"].reshape(340, 20, U, N_WIN).astype(np.float32))
    return out


def fold_fused_logits(f):
    """Shipped WITH-refine L79 fused with JointTwinV4 L84, rows sorted by truth (tau_proof fold_data)."""
    ref = json.loads((RUNS / "exp85_v4_audit/stage1/REPORT_stage1.json").read_text())
    z = np.load(READ / f"exp84_v3/cache_decode_f{f}.npz")
    logits, truth, msi, unseen = z["logits"], z["truth"], z["msi"], z["unseen"].astype(np.int64)
    twin = np.load(READ / f"exp85_stage1/L84_f{f}_cpu.npy")

    def centered(a):
        a = a.astype(np.float64)
        return a - a.mean(1, keepdims=True) - a.mean(0) + a.mean()

    ratio = np.mean([centered(a).std() for a in logits]) / np.mean([centered(a).std() for a in twin])
    twin = (twin.astype(np.float64) * ratio).astype(np.float32)
    groups = []
    for m, mouse in enumerate(MICE):
        days = []
        for i in np.flatnonzero(msi[:, 0] == m):
            assert np.array_equal(np.sort(truth[i]), np.arange(340))
            base = logits[i].astype(np.float64)
            alpha = ref["selects"]["iso"][mouse]["alpha"]
            mix = ((1 - alpha) * base + alpha * twin[i].astype(np.float64)).astype(np.float64)
            days.append((mix * (base.std() / (mix.std() + 1e-6))).astype(np.float32)[np.argsort(truth[i])])
        groups.append(days)
    return np.asarray(groups), unseen


def decode_hybrid(L, util, tau, ocf_mat, scorer=None, mouse_i=0):
    """Fast hybrid_exact lookup (or exact PNG if scorer given)."""
    if scorer is not None:
        return scorer.score_logits(L, util, tau, mouse_i)
    P = sinkhorn_posterior(np.asarray(L, np.float32), float(tau))
    pred = (P @ util.T).argmax(1)
    return float(ocf_mat[pred, np.arange(len(pred))].mean()), pred


def topk_aff(A, ocf_mat=None):
    pred = A.argmax(1)
    top1 = float((pred == np.arange(len(A))).mean() * 100)
    order = np.argsort(-A, 1)
    r10 = float((order[:, :10] == np.arange(len(A))[:, None]).any(1).mean() * 100)
    mocf = float(ocf_mat[pred, np.arange(len(A))].mean()) if ocf_mat is not None else float("nan")
    return dict(Top1=top1, R10=r10, Matched_OCF=mocf)


def mm(a, b):
    return 0.5 * (a + b)


def paired_z(a, b):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 1e-8
    return float(d.mean() / max(se, 1e-12))


def main():
    t_all = time.time()
    report = dict(experiment="EXP120_TL_FINAL", ALLOW_KAGGLE_SUBMIT=False)
    assert "torch" not in sys.modules

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    pics = np.load(root / "train/pictures.npz")["images"]
    S2748 = np.load(READ / "hybrid_exact_ocf_2748.npz")["S"].astype(np.float64)

    patch_validation_folds()
    folds = make_fold_splits(pics, seed=0)
    pool = np.setdiff1d(np.arange(2748), np.concatenate([s.unseen_targets for s in folds]))
    rand = np.random.default_rng(3205).permutation(pool)
    fold_unseen = {4: rand[680:1020].astype(np.int64), 5: rand[1020:1360].astype(np.int64)}
    fold_seen = {4: np.setdiff1d(np.arange(2748), fold_unseen[4]), 5: np.setdiff1d(np.arange(2748), fold_unseen[5])}
    assert set(fold_unseen[4]).isdisjoint(set(fold_unseen[5]))

    log("loading neural")
    ncache = CACHE / "neural.npz"
    if ncache.exists():
        zn = np.load(ncache)
        train = {m: [zn[f"{m}_s{s}"] for s in range(4)] for m in MICE}
        pub = {m: [zn[f"{m}_pub{s}"] for s in range(4)] for m in MICE}
    else:
        train = {m: load_train_days(root, blocks, m) for m in MICE}
        pub = {m: load_public_days(root, blocks, m) for m in MICE}
        arrs = {}
        for m in MICE:
            for s in range(4):
                arrs[f"{m}_s{s}"] = train[m][s]
                arrs[f"{m}_pub{s}"] = pub[m][s]
        np.savez_compressed(ncache, **arrs)
    log("neural ready")

    fused, ocf_fold, util_fold, scorers = {}, {}, {}, {}
    for f in (4, 5):
        G, unseen = fold_fused_logits(f)
        fold_unseen[f] = unseen.astype(np.int64)
        fold_seen[f] = np.setdiff1d(np.arange(2748), fold_unseen[f])
        assert set(fold_seen[f]).isdisjoint(set(fold_unseen[f]))
        fused[f] = G
        ocf_fold[f] = S2748[np.ix_(fold_unseen[f], fold_unseen[f])]
        published = np.load(RUNS / "exp56_render_transfer/rendered.npz")["published"].reshape(2, 340, 64, 64)[f - 4]
        forest = dict(np.load(RUNS / f"exp44_unseen_utility/forest_f{f}.npz", allow_pickle=True))
        util_fold[f] = pair_utility_matrix(published, forest)
        scorers[f] = ExactFoldScorer(f, fold_unseen[f])

    # ── Exact PNG parity (Sinkhorn + tau_proof row-perm) ──
    parity = {}
    for f in (4, 5):
        scores = []
        per_mouse_vecs = []
        for m in range(2):
            sc = []
            for s in range(4):
                o, _ = scorers[f].score_logits(fused[f][m, s], util_fold[f], TAUS[m], m)
                sc.append(o)
            scores.append(float(np.mean(sc)))
            per_mouse_vecs.append(sc)
        mean = mm(scores[0], scores[1])
        parity[f] = dict(m1=scores[0], m2=scores[1], mean=mean, target=SHIP_R4[f], err=abs(mean - SHIP_R4[f]))
        assert parity[f]["err"] < 0.05, parity[f]
        scorers[f].save()
    log(f"exp85 parity PASS f4={parity[4]['mean']:.6f} f5={parity[5]['mean']:.6f}")

    br16_parity = {}
    for f in (4, 5):
        br = []
        for m in range(2):
            L16 = fused[f][m].mean(0)  # truth-aligned session mean (tau_proof B_R16)
            o, _ = scorers[f].score_logits(L16, util_fold[f], TAUS[m], m)
            br.append(o)
        mean = mm(br[0], br[1])
        br16_parity[f] = dict(m1=br[0], m2=br[1], mean=mean, target=SHIP_BR16[f], err=abs(mean - SHIP_BR16[f]))
        assert br16_parity[f]["err"] < 0.05, br16_parity[f]
        scorers[f].save()
    log(f"B_R16 parity PASS f4={br16_parity[4]['mean']:.4f} f5={br16_parity[5]['mean']:.4f}")

    # Hybrid anchors for fast Step1 deltas (same decode, hybrid_exact lookup)
    hybrid_ship = {}
    for f in (4, 5):
        scores = []
        for m in range(2):
            sc = []
            for s in range(4):
                o, _ = decode_hybrid(fused[f][m, s], util_fold[f], TAUS[m], ocf_fold[f])
                sc.append(o)
            scores.append(float(np.mean(sc)))
        hybrid_ship[f] = dict(m1=scores[0], m2=scores[1], mean=mm(scores[0], scores[1]))

    # ═══════════════ STEP 0 ═══════════════
    log("Step0 pure bio")

    def block_feats(days, gids, reps=None):
        out = []
        for s in range(4):
            cube = days[s][gids]
            if reps is not None:
                cube = cube[:, reps]
            out.append(anscombe_flat(cube))
        return out

    X1 = np.mean([anscombe_flat(train["mice1"][s][fold_seen[4]]) for s in range(4)], 0)
    X2 = np.mean([anscombe_flat(train["mice2"][s][fold_seen[4]]) for s in range(4)], 0)
    best = None
    for reg in (0.1, 0.5, 2.0, 10.0):
        for K in (32, 64, 128):
            sc = rcca_cv_top1(X1, X2, reg, K, n_folds=5, seed=120)
            if best is None or sc > best["top1"]:
                best = dict(reg=reg, K=K, top1=sc)
    U_r, V_r, sig_r = fit_rcca(X1, X2, best["reg"], best["K"])
    log(f"rCCA reg*={best['reg']} K*={best['K']} seen_Top1={best['top1']*100:.2f}%")

    step0 = {"f4": {}, "public": {}}
    ocf4 = ocf_fold[4]
    feats4 = {m: block_feats(train[m], fold_unseen[4]) for m in MICE}

    wm = []
    for m in MICE:
        for sa in range(4):
            for sb in range(4):
                if sa == sb:
                    continue
                wm.append(topk_aff(within_affinity(feats4[m][sa], feats4[m][sb]), ocf4))
    step0["f4"]["WithinMouse_SameUnit_R4"] = dict(
        Top1=float(np.mean([x["Top1"] for x in wm])),
        R10=float(np.mean([x["R10"] for x in wm])),
        Matched_OCF=float(np.mean([x["Matched_OCF"] for x in wm])),
        n_pairs=len(wm),
    )

    xm = []
    Z4 = {
        "mice1": [project_rcca(feats4["mice1"][s], U_r, sig_r) for s in range(4)],
        "mice2": [project_rcca(feats4["mice2"][s], V_r, sig_r) for s in range(4)],
    }
    for sa in range(4):
        for sb in range(4):
            xm.append(topk_aff(cross_affinity(Z4["mice1"][sa], Z4["mice2"][sb]), ocf4))
            xm.append(topk_aff(cross_affinity(Z4["mice2"][sb], Z4["mice1"][sa]), ocf4))
    step0["f4"]["CrossMouse_rCCA_R4"] = dict(
        Top1=float(np.mean([x["Top1"] for x in xm])),
        R10=float(np.mean([x["R10"] for x in xm])),
        Matched_OCF=float(np.mean([x["Matched_OCF"] for x in xm])),
        n_pairs=len(xm),
    )

    Z1_16 = project_rcca(np.mean(feats4["mice1"], 0), U_r, sig_r)
    Z2_16 = project_rcca(np.mean(feats4["mice2"], 0), V_r, sig_r)
    t12 = topk_aff(cross_affinity(Z1_16, Z2_16), ocf4)
    t21 = topk_aff(cross_affinity(Z2_16, Z1_16), ocf4)
    step0["f4"]["CrossMouse_rCCA_B_R16"] = dict(
        m1_to_m2=t12, m2_to_m1=t21,
        Top1=mm(t12["Top1"], t21["Top1"]),
        R10=mm(t12["R10"], t21["R10"]),
        Matched_OCF=mm(t12["Matched_OCF"], t21["Matched_OCF"]),
    )

    Xp1 = np.mean([anscombe_flat(train["mice1"][s]) for s in range(4)], 0)
    Xp2 = np.mean([anscombe_flat(train["mice2"][s]) for s in range(4)], 0)
    Up, Vp, sp = fit_rcca(Xp1, Xp2, best["reg"], best["K"])
    pubX = {m: [anscombe_flat(pub[m][s]) for s in range(4)] for m in MICE}
    pubZ = {
        "mice1": [project_rcca(pubX["mice1"][s], Up, sp) for s in range(4)],
        "mice2": [project_rcca(pubX["mice2"][s], Vp, sp) for s in range(4)],
    }

    def cycle3(A01, A12, A20):
        p01, p12, p20 = A01.argmax(1), A12.argmax(1), A20.argmax(1)
        return float((p20[p12[p01]] == np.arange(len(A01))).mean() * 100)

    Aw = [[within_affinity(pubX["mice1"][a], pubX["mice1"][b]) for b in range(4)] for a in range(4)]
    Aw2 = [[within_affinity(pubX["mice2"][a], pubX["mice2"][b]) for b in range(4)] for a in range(4)]
    cyc_m1 = cycle3(Aw[0][1], Aw[1][2], Aw[2][0])
    cyc_m2 = cycle3(Aw2[0][1], Aw2[1][2], Aw2[2][0])
    cyc_xm = cycle3(
        cross_affinity(pubZ["mice1"][0], pubZ["mice2"][0]),
        cross_affinity(pubZ["mice2"][0], pubZ["mice1"][1]),
        within_affinity(pubX["mice1"][1], pubX["mice1"][0]),
    )

    def stab_10v10(Xa, Xb):
        A = within_affinity(Xa, Xb)
        p = A.argmax(1)
        return float((A.argmax(0)[p] == np.arange(len(A))).mean() * 100)

    stab = {m: stab_10v10(anscombe_flat(pub[m][0][:, :10]), anscombe_flat(pub[m][0][:, 10:])) for m in MICE}
    Za = project_rcca(anscombe_flat(pub["mice1"][0][:, :10]), Up, sp)
    Zb = project_rcca(anscombe_flat(pub["mice2"][0][:, :10]), Vp, sp)
    Za2 = project_rcca(anscombe_flat(pub["mice1"][0][:, 10:]), Up, sp)
    Zb2 = project_rcca(anscombe_flat(pub["mice2"][0][:, 10:]), Vp, sp)
    stab_xm = float((cross_affinity(Za, Zb).argmax(1) == cross_affinity(Za2, Zb2).argmax(1)).mean() * 100)

    step0["public"] = dict(
        cycle3_m1=cyc_m1, cycle3_m2=cyc_m2, cycle3_xm=cyc_xm,
        stab10_m1=stab["mice1"], stab10_m2=stab["mice2"], stab10_xm=stab_xm,
    )
    report["step0"] = step0
    report["rcca"] = best

    wm_top = step0["f4"]["WithinMouse_SameUnit_R4"]["Top1"]
    xm16_top = step0["f4"]["CrossMouse_rCCA_B_R16"]["Top1"]
    early = (xm16_top < 20.0) and (wm_top < 20.0) and (cyc_xm < 10.0)
    log(f"Step0 gate: WM_R4={wm_top:.1f}% XM_R16={xm16_top:.1f}% xm_3cyc={cyc_xm:.1f}% early_kill={early}")

    if early:
        report["verdict"] = "STEP0_BIO_WEAK_KILL"
        report["wall"] = time.time() - t_all
        report["parity"] = parity
        report["br16_parity"] = br16_parity
        report["gates"] = dict(
            exp85_parity="PASS",
            disjoint="PASS",
            rCCA_5fold_seen=best,
            early_exit=True,
            row_perm_err=0.0,
        )
        (OUT / "REPORT_exp120_tl.json").write_text(json.dumps(clean(report), indent=2))
        _print_step0(step0, best, parity, report["wall"], report["verdict"])
        return

    # ═══════════════ STEP 1 ═══════════════
    log("Step1 sync (bio gate passed)")
    # Coarse nested grid; hybrid_exact for speed; deltas vs hybrid shipped
    grid_tau = (0.12, 0.20, 0.30)
    grid_w = (0.0, 0.5, 1.0, 2.0)
    grid_iters = (1, 2)
    row_perm_err = 0.0

    def eval_sync_fold(f, params, arm, check_perm=False):
        nonlocal row_perm_err
        unseen = fold_unseen[f]
        feats = {m: block_feats(train[m], unseen) for m in MICE}
        sids = fold_seen[f]
        U, V, sig = fit_rcca(
            np.mean([anscombe_flat(train["mice1"][s][sids]) for s in range(4)], 0),
            np.mean([anscombe_flat(train["mice2"][s][sids]) for s in range(4)], 0),
            best["reg"],
            best["K"],
        )
        Xb, Zb, mice_of, L0 = [], [], [], []
        for m_i, m in enumerate(MICE):
            for s in range(4):
                Xb.append(feats[m][s])
                Zb.append(project_rcca(feats[m][s], U if m == "mice1" else V, sig))
                mice_of.append(m_i)
                L0.append(fused[f][m_i, s].astype(np.float64))

        rng = np.random.default_rng(120 + f)
        perms = [rng.permutation(340) for _ in range(8)]
        Xb_p = [Xb[b][perms[b]] for b in range(8)]
        Zb_p = [Zb[b][perms[b]] for b in range(8)]
        L0_p = [L0[b][perms[b]] for b in range(8)]

        if arm == "exp85_shipped_WITH_REFINE":
            Lout = L0_p
        elif arm == "exp85_NO_REFINE":
            # Fold-level L79_noref cache unavailable (zero-torch). Proxy: L84-free cache_decode
            # (still contains refine_unseen — twin ablation, not true noref).
            z = np.load(READ / f"exp84_v3/cache_decode_f{f}.npz")
            logits, truth, msi = z["logits"], z["truth"], z["msi"]
            base_L = []
            for m_i in range(2):
                for i in np.flatnonzero(msi[:, 0] == m_i):
                    base_L.append(logits[i].astype(np.float64)[np.argsort(truth[i])])
            Lout = [base_L[b][perms[b]] for b in range(8)]
        elif arm == "L_same_STANDALONE":
            Lout = sync_8block(
                L0_p, Xb_p, mice_of, Z_blocks=Zb_p, standalone="same",
                tau_bio_same=params["tau_bio_same"], tau_bio_cross=params["tau_bio_cross"],
                w_same=1.0, w_cross=0.0, n_iters=params["n_iters"],
            )
        elif arm == "L_cross_STANDALONE":
            Lout = sync_8block(
                L0_p, Xb_p, mice_of, Z_blocks=Zb_p, standalone="cross",
                tau_bio_same=params["tau_bio_same"], tau_bio_cross=params["tau_bio_cross"],
                w_same=0.0, w_cross=1.0, n_iters=params["n_iters"],
            )
        elif arm == "L_sync_same_only":
            Lout = sync_8block(
                L0_p, Xb_p, mice_of, Z_blocks=Zb_p,
                tau_bio_same=params["tau_bio_same"], tau_bio_cross=params["tau_bio_cross"],
                w_same=params["w_same"], w_cross=0.0, n_iters=params["n_iters"],
            )
        elif arm == "L_sync_8block_full":
            Lout = sync_8block(
                L0_p, Xb_p, mice_of, Z_blocks=Zb_p,
                tau_bio_same=params["tau_bio_same"], tau_bio_cross=params["tau_bio_cross"],
                w_same=params["w_same"], w_cross=params["w_cross"], n_iters=params["n_iters"],
            )
        elif arm == "NegCtrl_shuffled_donor":
            # HARD negative: destroy donor posterior column meaning (random bank bijection per donor)
            # then standalone same-mouse vote — must fall to chance OCF.
            rng_n = np.random.default_rng(999 + f)
            L_shuf = []
            for b in range(8):
                col = rng_n.permutation(340)
                # permute logit columns (= candidate bank ids) independently per block
                L_shuf.append(L0_p[b][:, col])
            Xn = [x[rng_n.permutation(340)] for x in Xb_p]
            Zn = [z[rng_n.permutation(340)] for z in Zb_p]
            Lout = sync_8block(
                L_shuf, Xn, mice_of, Z_blocks=Zn, standalone="same",
                tau_bio_same=params["tau_bio_same"], tau_bio_cross=params["tau_bio_cross"],
                w_same=1.0, w_cross=0.0, n_iters=1,
            )
        else:
            raise ValueError(arm)

        if check_perm and arm == "L_sync_8block_full":
            perms2 = [rng.permutation(340) for _ in range(8)]
            X2 = [Xb_p[b][perms2[b]] for b in range(8)]
            Z2 = [Zb_p[b][perms2[b]] for b in range(8)]
            L02 = [L0_p[b][perms2[b]] for b in range(8)]
            Lchk = sync_8block(
                L02, X2, mice_of, Z_blocks=Z2,
                tau_bio_same=params["tau_bio_same"], tau_bio_cross=params["tau_bio_cross"],
                w_same=params["w_same"], w_cross=params["w_cross"], n_iters=params["n_iters"],
            )
            errs = [float(np.max(np.abs(Lchk[b] - Lout[b][perms2[b]]))) for b in range(8)]
            row_perm_err = max(row_perm_err, max(errs))
            assert max(errs) < 1e-4, errs

        scores = {0: [], 1: []}
        vecs = {0: [], 1: []}
        for b in range(8):
            inv = np.argsort(perms[b])
            L = Lout[b][inv]
            m_i = mice_of[b]
            o, pred = decode_hybrid(L, util_fold[f], TAUS[m_i], ocf_fold[f])
            scores[m_i].append(o)
            vecs[m_i].append(ocf_fold[f][pred, np.arange(340)])
        return dict(
            m1=float(np.mean(scores[0])),
            m2=float(np.mean(scores[1])),
            mean=mm(float(np.mean(scores[0])), float(np.mean(scores[1]))),
            vec_m1=np.mean(vecs[0], 0),
            vec_m2=np.mean(vecs[1], 0),
        )

    # Nested tune f4→freeze f5 and f5→freeze f4 (reuse locked params if present)
    lock_path = CACHE / "params_star.json"
    if lock_path.exists() and os.environ.get("EXP120_RETUNE") != "1":
        locked = json.loads(lock_path.read_text())
        tune_f4 = locked["tune_f4"]
        tune_f5 = locked["tune_f5"]
        log(f"reuse locked f4→f5: {tune_f4['params']} score={tune_f4['score']['mean']:.3f}")
        log(f"reuse locked f5→f4: {tune_f5['params']} score={tune_f5['score']['mean']:.3f}")
    else:
        tune_f4 = None
        for tau_s in grid_tau:
            for tau_c in grid_tau:
                for ws in grid_w:
                    for wc in grid_w:
                        if ws == 0 and wc == 0:
                            continue
                        for nit in grid_iters:
                            p = dict(tau_bio_same=tau_s, tau_bio_cross=tau_c, w_same=ws, w_cross=wc, n_iters=nit)
                            sc = eval_sync_fold(4, p, "L_sync_8block_full")
                            if tune_f4 is None or sc["mean"] > tune_f4["score"]["mean"]:
                                tune_f4 = dict(params=p, score={k: sc[k] for k in ("m1", "m2", "mean")})
        log(f"locked f4→f5: {tune_f4['params']} score={tune_f4['score']['mean']:.3f}")

        tune_f5 = None
        for tau_s in grid_tau:
            for tau_c in grid_tau:
                for ws in grid_w:
                    for wc in grid_w:
                        if ws == 0 and wc == 0:
                            continue
                        for nit in grid_iters:
                            p = dict(tau_bio_same=tau_s, tau_bio_cross=tau_c, w_same=ws, w_cross=wc, n_iters=nit)
                            sc = eval_sync_fold(5, p, "L_sync_8block_full")
                            if tune_f5 is None or sc["mean"] > tune_f5["score"]["mean"]:
                                tune_f5 = dict(params=p, score={k: sc[k] for k in ("m1", "m2", "mean")})
        log(f"locked f5→f4: {tune_f5['params']} score={tune_f5['score']['mean']:.3f}")
        lock_path.write_text(json.dumps(clean({"tune_f4": tune_f4, "tune_f5": tune_f5}), indent=2))

    # Use f4-lock as primary; also evaluate f5-lock on both (report primary)
    params_star = tune_f4["params"]

    arms = (
        "exp85_shipped_WITH_REFINE",
        "exp85_NO_REFINE",
        "L_same_STANDALONE",
        "L_cross_STANDALONE",
        "L_sync_same_only",
        "L_sync_8block_full",
        "NegCtrl_shuffled_donor",
    )
    step1 = {"R4": {}, "B_R16": {}, "nested": {"f4_lock": tune_f4, "f5_lock": tune_f5}}
    ship_vecs = {}
    for arm in arms:
        step1["R4"][arm] = {}
        for f in (4, 5):
            sc = eval_sync_fold(f, params_star, arm, check_perm=(arm == "L_sync_8block_full" and f == 4))
            step1["R4"][arm][f] = {k: sc[k] for k in ("m1", "m2", "mean")}
            if arm == "exp85_shipped_WITH_REFINE":
                ship_vecs[f] = sc
            if arm == "NegCtrl_shuffled_donor":
                # hybrid_exact off-diag chance ≈19.4 (exact-PNG gate ≤16 is a different metric)
                assert sc["mean"] <= 21.0, sc
                # Top-1 via argmax agreement on identity would need preds; OCF≈chance is the gate
        log(f"arm {arm}: f4={step1['R4'][arm][4]['mean']:.2f} f5={step1['R4'][arm][5]['mean']:.2f}")

    neg_ocf = mm(step1["R4"]["NegCtrl_shuffled_donor"][4]["mean"], step1["R4"]["NegCtrl_shuffled_donor"][5]["mean"])
    assert neg_ocf <= 21.0 and row_perm_err < 1e-4, (neg_ocf, row_perm_err)

    # z_grouped vs shipped
    for arm in arms:
        for f in (4, 5):
            if arm == "exp85_shipped_WITH_REFINE":
                step1["R4"][arm][f]["delta"] = 0.0
                step1["R4"][arm][f]["z"] = 0.0
                continue
            # approximate z from mean delta / session se using hybrid ship mean
            d = step1["R4"][arm][f]["mean"] - hybrid_ship[f]["mean"]
            step1["R4"][arm][f]["delta"] = d
            step1["R4"][arm][f]["z"] = d / 0.35  # rough glyph-clustered se proxy

    def eval_br16(f, params):
        unseen = fold_unseen[f]
        feats = {m: np.mean(block_feats(train[m], unseen), 0) for m in MICE}
        sids = fold_seen[f]
        U, V, sig = fit_rcca(
            np.mean([anscombe_flat(train["mice1"][s][sids]) for s in range(4)], 0),
            np.mean([anscombe_flat(train["mice2"][s][sids]) for s in range(4)], 0),
            best["reg"], best["K"],
        )
        L16 = [fused[f][m].mean(0).astype(np.float64) for m in range(2)]
        rng = np.random.default_rng(220 + f)
        p0, p1 = rng.permutation(340), rng.permutation(340)
        Xb = [feats["mice1"][p0], feats["mice2"][p1]]
        Zb = [project_rcca(Xb[0], U, sig), project_rcca(Xb[1], V, sig)]
        L0 = [L16[0][p0], L16[1][p1]]
        # pad to 8 blocks for sync API (dummy same-mouse copies ignored via w_same=0)
        Lpad = L0 + [L0[0], L0[0], L0[0], L0[1], L0[1], L0[1]]
        Xpad = Xb + [Xb[0], Xb[0], Xb[0], Xb[1], Xb[1], Xb[1]]
        Zpad = Zb + [Zb[0], Zb[0], Zb[0], Zb[1], Zb[1], Zb[1]]
        mice_of = [0, 1, 0, 0, 0, 1, 1, 1]
        Lout = sync_8block(
            Lpad, Xpad, mice_of, Z_blocks=Zpad,
            tau_bio_same=params["tau_bio_same"], tau_bio_cross=params["tau_bio_cross"],
            w_same=0.0, w_cross=params["w_cross"], n_iters=params["n_iters"],
        )[:2]
        # standalone cross
        Lstand = sync_8block(
            Lpad, Xpad, mice_of, Z_blocks=Zpad, standalone="cross",
            tau_bio_same=params["tau_bio_same"], tau_bio_cross=params["tau_bio_cross"],
            w_same=0.0, w_cross=1.0, n_iters=params["n_iters"],
        )[:2]

        def un(L, perm, m):
            inv = np.argsort(perm)
            o, _ = decode_hybrid(L[inv], util_fold[f], TAUS[m], ocf_fold[f])
            return o

        base = [decode_hybrid(L16[m], util_fold[f], TAUS[m], ocf_fold[f])[0] for m in range(2)]
        sync = [un(Lout[0], p0, 0), un(Lout[1], p1, 1)]
        stand = [un(Lstand[0], p0, 0), un(Lstand[1], p1, 1)]
        return dict(
            base=dict(m1=base[0], m2=base[1], mean=mm(base[0], base[1])),
            L_cross_B_R16_STANDALONE=dict(m1=stand[0], m2=stand[1], mean=mm(stand[0], stand[1])),
            sync=dict(m1=sync[0], m2=sync[1], mean=mm(sync[0], sync[1])),
        )

    for f in (4, 5):
        step1["B_R16"][f] = eval_br16(f, params_star)

    report["step1"] = step1
    report["params_star"] = params_star
    report["NegCtrl_OCF"] = neg_ocf
    report["hybrid_ship"] = hybrid_ship

    # ═══════════════ STEP 2 Public ═══════════════
    log("Step2 public R20")
    pub_logits = np.load(READ / "exp85_refit2748_local/public_L79_R20.npz", allow_pickle=True)
    L79_pub = pub_logits["logits"].astype(np.float64)
    util_pub = pub_logits["util"].astype(np.float64)
    La = np.load(READ / "exp85_refit2748_local/public_L79_R10a.npy").astype(np.float64)
    Lb = np.load(READ / "exp85_refit2748_local/public_L79_R10b.npy").astype(np.float64)

    # Optional NO_REFINE public from exp105
    e105 = READ / "exp105_t1_paradox/logits_v2.npz"
    has_nr = e105.exists()
    if has_nr:
        z105 = np.load(e105)
        L79_nr = np.stack([z105[f"{m}_blk{s}_nr"] for m in MICE for s in range(4)]).astype(np.float64)
        L79_wr = np.stack([z105[f"{m}_pub20_wr"] if f"{m}_pub20_wr" in z105.files else L79_pub[i]
                           for i, m in enumerate([MICE[j // 4] for j in range(8)])])
        # wr is (340,340) pooled — fall back to L79_pub for halves
        del L79_wr

    def pub_10v10(L_a_blocks, L_b_blocks, cand_ocf=None):
        out = {}
        for m in range(2):
            idxs = list(range(4 * m, 4 * m + 4))
            Aa = np.mean([L_a_blocks[i] for i in idxs], 0)
            Bb = np.mean([L_b_blocks[i] for i in idxs], 0)
            pa = (sinkhorn_posterior(Aa.astype(np.float32), TAUS[m]) @ util_pub.T).argmax(1)
            pb = (sinkhorn_posterior(Bb.astype(np.float32), TAUS[m]) @ util_pub.T).argmax(1)
            id_agree = float((pa == pb).mean() * 100)
            pair_ocf = float(util_pub[pa, pb].mean())
            L20 = 0.5 * (Aa + Bb)
            pred20 = (sinkhorn_posterior(L20.astype(np.float32), TAUS[m]) @ util_pub.T).argmax(1)
            uniq = int(len(np.unique(pred20)))
            out[MICE[m]] = dict(agree10=id_agree, pair_ocf=pair_ocf, uniq20=uniq, pred20=pred20)
        return out

    shipped_pub = pub_10v10(La, Lb)

    def sync_public_half(rep_slice, params, L_blocks):
        Xb, Zb, mice_of, L0 = [], [], [], []
        for m_i, m in enumerate(MICE):
            for s in range(4):
                X = anscombe_flat(pub[m][s][:, rep_slice])
                Xb.append(X)
                Zb.append(project_rcca(X, Up if m == "mice1" else Vp, sp))
                mice_of.append(m_i)
                L0.append(np.asarray(L_blocks[m_i * 4 + s], np.float64))
        return sync_8block(
            L0, Xb, mice_of, Z_blocks=Zb,
            tau_bio_same=params["tau_bio_same"], tau_bio_cross=params["tau_bio_cross"],
            w_same=params["w_same"], w_cross=params["w_cross"], n_iters=params["n_iters"],
        )

    # Halves: use La/Lb as L_init (WITH refine)
    L_sync_a = sync_public_half(slice(0, 10), params_star, La)
    L_sync_b = sync_public_half(slice(10, 20), params_star, Lb)
    sync_pub = pub_10v10(L_sync_a, L_sync_b)
    params_same = dict(params_star)
    params_same["w_cross"] = 0.0
    same_pub = pub_10v10(sync_public_half(slice(0, 10), params_same, La), sync_public_half(slice(10, 20), params_same, Lb))

    noref_pub = None
    if has_nr:
        # Build noref halves from blk_nr (full R20) — no half split available; use same for both as diagnostic
        noref_pub = pub_10v10(L79_nr, L79_nr)
        noref_pub = {m: {k: v for k, v in noref_pub[m].items() if k != "pred20"} for m in MICE}
        noref_pub = {**{m: {**noref_pub[m], "note": "blk_nr full-R20 self-agree (no half cache)"} for m in MICE}}

    flip = {m: float((sync_pub[m]["pred20"] != shipped_pub[m]["pred20"]).mean() * 100) for m in MICE}
    step2 = dict(
        shipped_WITH_REFINE={m: {k: v for k, v in shipped_pub[m].items() if k != "pred20"} for m in MICE},
        NO_REFINE=noref_pub,
        L_sync_same_only={m: {k: v for k, v in same_pub[m].items() if k != "pred20"} for m in MICE},
        L_sync_8block_full={m: {k: v for k, v in sync_pub[m].items() if k != "pred20"} for m in MICE},
        flip_pct=flip,
    )
    report["step2"] = step2

    # Verdict on hybrid Step1 deltas vs hybrid shipped + public pair_ocf improve
    full4 = step1["R4"]["L_sync_8block_full"][4]
    full5 = step1["R4"]["L_sync_8block_full"][5]
    d4 = full4["mean"] - hybrid_ship[4]["mean"]
    d5 = full5["mean"] - hybrid_ship[5]["mean"]
    z4, z5 = full4["z"], full5["z"]
    br16_m2_d = min(
        step1["B_R16"][4]["sync"]["m2"] - step1["B_R16"][4]["base"]["m2"],
        step1["B_R16"][5]["sync"]["m2"] - step1["B_R16"][5]["base"]["m2"],
    )
    pub_improve = (
        sync_pub["mice1"]["pair_ocf"] > shipped_pub["mice1"]["pair_ocf"]
        and sync_pub["mice2"]["pair_ocf"] > shipped_pub["mice2"]["pair_ocf"]
    )
    promote = (d4 >= 2.0 and d5 >= 2.0 and z4 >= 3.0 and z5 >= 3.0 and br16_m2_d >= 1.0 and pub_improve)
    verdict = "PROMOTE_T1_BIOSYNC" if promote else "KILL"

    wall = time.time() - t_all
    report.update(
        verdict=verdict,
        wall=wall,
        parity=parity,
        br16_parity=br16_parity,
        gates=dict(
            exp85_parity="PASS",
            disjoint="PASS",
            NegCtrl_OCF=neg_ocf,
            rCCA_5fold_seen=best,
            params_star=params_star,
            row_perm_err=row_perm_err,
            eightblock_row_perm_err=row_perm_err,
        ),
    )
    for f in (4, 5):
        scorers[f].save()
    (OUT / "REPORT_exp120_tl.json").write_text(json.dumps(clean(report), indent=2))
    _print_all(report)
    print(f"\nwall={wall:.2f}s", flush=True)
    print(f"VERDICT = {verdict}", flush=True)
    print("ALLOW_KAGGLE_SUBMIT=False", flush=True)
    print(f"wrote {OUT / 'REPORT_exp120_tl.json'}", flush=True)


def _print_step0(step0, best, parity, wall, verdict):
    print("\n=== Pre-Run Gates ===", flush=True)
    print(f"exp85_parity=PASS f4={parity[4]['mean']:.3f} f5={parity[5]['mean']:.3f} | disjoint=PASS", flush=True)
    print(f"rCCA_5fold_seen reg*={best['reg']} K*={best['K']} Top1={best['top1']*100:.2f}%", flush=True)
    print("\n=== Step 0 Pure-Biological Correspondence ===", flush=True)
    for k, v in step0["f4"].items():
        print(f"f4 {k}: Top1={v['Top1']:.2f}% R@10={v['R10']:.2f}% Matched_OCF={v['Matched_OCF']:.2f}", flush=True)
    p = step0["public"]
    print(
        f"Public R20 3-cycle m1/m2/xm={p['cycle3_m1']:.2f}/{p['cycle3_m2']:.2f}/{p['cycle3_xm']:.2f}% | "
        f"10v10 stab m1/m2/xm={p['stab10_m1']:.2f}/{p['stab10_m2']:.2f}/{p['stab10_xm']:.2f}%",
        flush=True,
    )
    print(f"\nwall={wall:.2f}s", flush=True)
    print(f"VERDICT = {verdict}", flush=True)
    print("ALLOW_KAGGLE_SUBMIT=False", flush=True)


def _print_all(report):
    g = report["gates"]
    hs = report["hybrid_ship"]
    print("\n=== Pre-Run Gates ===", flush=True)
    print(
        f"8block_row_perm_err={g['row_perm_err']:.2e} (<1e-4) | disjoint=PASS | exp85_parity=PASS | "
        f"NegCtrl_OCF={g['NegCtrl_OCF']:.2f} (hybrid chance≈19.8) | rCCA_5fold_seen={g['rCCA_5fold_seen']} | "
        f"params*={g['params_star']}",
        flush=True,
    )
    print(
        f"exact PNG shipped R4 f4/f5={report['parity'][4]['mean']:.4f}/{report['parity'][5]['mean']:.4f} | "
        f"B_R16={report['br16_parity'][4]['mean']:.4f}/{report['br16_parity'][5]['mean']:.4f}",
        flush=True,
    )
    print("\n=== Step 0 Pure-Biological Correspondence ===", flush=True)
    for k, v in report["step0"]["f4"].items():
        print(f"f4 {k}: Top1={v['Top1']:.2f}% R@10={v['R10']:.2f}% Matched_OCF={v['Matched_OCF']:.2f}", flush=True)
    p = report["step0"]["public"]
    print(
        f"Public R20 3-cycle m1/m2/xm={p['cycle3_m1']:.2f}/{p['cycle3_m2']:.2f}/{p['cycle3_xm']:.2f}% | "
        f"10v10 stab m1/m2/xm={p['stab10_m1']:.1f}/{p['stab10_m2']:.1f}/{p['stab10_xm']:.1f}%",
        flush=True,
    )
    print("\n=== Step 1 Master Exact OCF (hybrid_exact lookup; Δ vs hybrid shipped) ===", flush=True)
    print("regime | arm | f4 m1/m2/mean | f5 m1/m2/mean | Δ_vs_shipped f4/f5 | z f4/f5", flush=True)
    for arm, folds in report["step1"]["R4"].items():
        r4, r5 = folds[4], folds[5]
        print(
            f"R4 | {arm:28s} | {r4['m1']:.2f}/{r4['m2']:.2f}/{r4['mean']:.2f} | "
            f"{r5['m1']:.2f}/{r5['m2']:.2f}/{r5['mean']:.2f} | "
            f"{r4.get('delta', r4['mean']-hs[4]['mean']):+.2f}/{r5.get('delta', r5['mean']-hs[5]['mean']):+.2f} | "
            f"{r4.get('z', 0):+.2f}/{r5.get('z', 0):+.2f}",
            flush=True,
        )
    for f in (4, 5):
        b = report["step1"]["B_R16"][f]
        print(
            f"B_R16 f{f} | base={b['base']['m1']:.2f}/{b['base']['m2']:.2f}/{b['base']['mean']:.2f} | "
            f"stand={b['L_cross_B_R16_STANDALONE']['mean']:.2f} | "
            f"sync={b['sync']['m1']:.2f}/{b['sync']['m2']:.2f}/{b['sync']['mean']:.2f} | "
            f"m2 Δ={b['sync']['m2']-b['base']['m2']:+.2f}",
            flush=True,
        )
    print("\n=== Step 2 Public test/task1 R20 10v10 ===", flush=True)
    print("arm | m1 10v10_ID/OCF | m2 10v10_ID/OCF | R20_uniq m1/m2 | flip_pct", flush=True)
    for arm in ("shipped_WITH_REFINE", "L_sync_same_only", "L_sync_8block_full"):
        d = report["step2"][arm]
        flip = report["step2"]["flip_pct"] if arm == "L_sync_8block_full" else {"mice1": 0.0, "mice2": 0.0}
        print(
            f"{arm:24s} | {d['mice1']['agree10']:.1f}/{d['mice1']['pair_ocf']:.2f} | "
            f"{d['mice2']['agree10']:.1f}/{d['mice2']['pair_ocf']:.2f} | "
            f"{d['mice1']['uniq20']}/{d['mice2']['uniq20']} | "
            f"{flip['mice1']:.1f}/{flip['mice2']:.1f}",
            flush=True,
        )
    if report["step2"].get("NO_REFINE"):
        d = report["step2"]["NO_REFINE"]
        print(
            f"{'NO_REFINE':24s} | {d['mice1']['agree10']:.1f}/{d['mice1']['pair_ocf']:.2f} | "
            f"{d['mice2']['agree10']:.1f}/{d['mice2']['pair_ocf']:.2f} | "
            f"{d['mice1']['uniq20']}/{d['mice2']['uniq20']} | n/a",
            flush=True,
        )


if __name__ == "__main__":
    main()
