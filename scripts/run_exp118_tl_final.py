#!/usr/bin/env python3
"""EXP118_TL_FINAL — ≤60s read-only blindspot audit (CPU, zero torch/training)."""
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
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr, spearmanr

from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import glyph_features
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp98_truth.common import load_cand_bits
from src.ocf.ocf_native import score_image

OUT = ROOT / "runs/exp118_blindspot_audit"
OUT.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")

assert "torch" not in sys.modules


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e118] {msg}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (list, tuple)):
        return [clean(x) for x in o]
    return o


def rich_features(bank):
    coarse = gaussian_filter(bank, (0, 4, 4))[:, 4::8, 4::8].reshape(len(bank), -1)
    out = [glyph_features(bank), coarse]
    xx, xy, yy = [gaussian_filter(bank, (0, 4, 4), order=o) for o in ((0, 2, 0), (0, 1, 1), (0, 0, 2))]
    for a in np.arange(4) * np.pi / 4:
        c, s = np.cos(a), np.sin(a)
        v = c * c * xx + 2 * s * c * xy + s * s * yy
        out.append(gaussian_filter(v * v, (0, 6, 6))[:, 4::8, 4::8].reshape(len(bank), -1))
    return np.concatenate(out, axis=1)


def mm(a, b):
    return 0.5 * (a + b)


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> list[str]:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    out = []
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        row = f"{k:4d}| {l}"
        print(row, flush=True)
        out.append(f"{path.name}:{k}: {l}")
    return out


# ── Audit 2 helpers ─────────────────────────────────────────────
def counts_GRUT(path, U, G, R, by_target=False):
    d = load_block(path, U, windows=[(i, i + 1) for i in range(25)])
    X = d["X"]
    assert X.shape[0] == G * R, (X.shape, G, R)
    feat = X.shape[1]
    assert feat % 25 == 0
    U_chk = feat // 25
    assert U_chk == U, (U_chk, U)
    bins = X.reshape(-1, U, 25)
    if by_target:
        y = d["y"]
        assert y is not None
        order = np.lexsort((d["ids"].astype(str), y))
        assert np.array_equal(y[order], np.repeat(np.arange(G), R))
        return bins[order].reshape(G, R, U, 25).astype(np.float32), d["ids"]
    # test blocks: group_ptr packs R trials per glyph row
    gp = d["gp"]
    diffs = np.unique(np.diff(gp))
    assert len(gp) - 1 == G and len(diffs) == 1 and int(diffs[0]) == R, (G, R, diffs)
    return bins.reshape(G, R, U, 25).astype(np.float32), d["ids"]


def r2v2_multivar(X, centered=True):
    """EXP115-style: median over glyphs of halfA↔halfB cosine on flattened U*T."""
    a = X[:, : X.shape[1] // 2].mean(1).reshape(len(X), -1)
    b = X[:, X.shape[1] // 2 :].mean(1).reshape(len(X), -1)
    if centered:
        a = a - a.mean(0)
        b = b - b.mean(0)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    r = (a * b).sum(1) / den
    return float(np.nanmedian(np.clip(r, -1, 1)))


def unit_stats(X):
    """X: (G,R,U,T) → per-unit medians + multivariate r_2v2 (public metric)."""
    G, R, U, T = X.shape
    rates = X.sum(-1)  # G,R,U
    gm = rates.mean(1)  # G,U
    vb = gm.var(0)
    vw = rates.var(1).mean(0)
    F = vb / np.maximum(vw, 1e-12)
    mean_rate = rates.mean((0, 1))
    # per-unit 2v2 across glyphs (diagnostic)
    a = rates[:, : R // 2].mean(1)
    b = rates[:, R // 2 :].mean(1)
    ac, bc = a - a.mean(0), b - b.mean(0)
    r_c = np.empty(U)
    r_u = np.empty(U)
    for u in range(U):
        au, bu = ac[:, u], bc[:, u]
        du = np.linalg.norm(au) * np.linalg.norm(bu) + 1e-12
        r_c[u] = float(np.clip(np.dot(au, bu) / du, -1, 1))
        au2, bu2 = a[:, u], b[:, u]
        du2 = np.linalg.norm(au2) * np.linalg.norm(bu2) + 1e-12
        r_u[u] = float(np.clip(np.dot(au2, bu2) / du2, -1, 1))
    return dict(
        var_between=float(np.median(vb)),
        var_within=float(np.median(vw)),
        F_ratio=float(np.median(F)),
        mean_rate=float(np.median(mean_rate)),
        r_2v2=r2v2_multivar(X, centered=True),  # public multivariate metric
        uncentered_cos=r2v2_multivar(X, centered=False),
        centered_cos=r2v2_multivar(X, centered=True),
        r_2v2_per_unit_med=float(np.median(r_c)),
        uncentered_cos_per_unit_med=float(np.median(r_u)),
    )


def pairwise_cos_dist(F):
    X = F - F.mean(0)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    # sample pairs for speed if large
    n = len(X)
    if n > 400:
        rng = np.random.default_rng(118)
        ix = rng.choice(n, 400, replace=False)
        X = X[ix]
        n = 400
    S = X @ X.T
    iu = np.triu_indices(n, 1)
    return float((1.0 - S[iu]).mean())


def total_spikes_rows(path, U):
    d = np.load(path)
    tp = d["trial_ptr"]
    nT = len(tp) - 1
    # spikes per trial
    nspk = np.diff(tp).astype(np.float64)
    # group to rows via group_ptr
    gp = d["group_ptr"]
    # mean spikes per group (glyph row)
    rows = []
    for i in range(len(gp) - 1):
        a, b = int(gp[i]), int(gp[i + 1])
        # trials a:b in trial index space — gp indexes into trials
        rows.append(float(nspk[a:b].sum()))
    return np.asarray(rows, np.float64), np.asarray(d["sample_ids"])


# ── Audit 4 helpers ─────────────────────────────────────────────
def build_B_2ms(path, U):
    d = np.load(path)
    tp, ss, ui, tgt = d["trial_ptr"], d["spike_samples"], d["unit_index"], d["target"]
    nT = len(tp) - 1
    m = (ss >= 1200) & (ss < 7500)
    ss2 = ((ss[m] - 1200) // 60).astype(np.int32)
    ui2 = ui[m].astype(np.int32)
    tr = np.repeat(np.arange(nT, dtype=np.int32), np.diff(tp).astype(np.int32))[m]
    idx = (tr.astype(np.int64) * U + ui2) * 105 + ss2
    B = (np.bincount(idx, minlength=nT * U * 105) > 0).astype(np.float32).reshape(nT, U, 105)
    order = np.argsort(tgt, kind="mergesort")
    B = B[order].reshape(2748, 4, U, 105)
    return B


def sync_probe(B):
    G, R, U, K = B.shape
    C = np.einsum("gruk,grvk->uv", B, B, optimize=True)
    iu, ju = np.triu_indices(U, 1)
    scores = C[iu, ju]
    top = np.argpartition(-scores, 300)[:300]
    pairs = list(zip(iu[top], ju[top]))
    # rates
    cnt = B.sum(-1)  # G,R,U
    raw_r, perp_r = [], []
    for u, v in pairs:
        y = (B[:, :, u, :] * B[:, :, v, :]).sum(-1)  # G,R
        a = y[:, :2].mean(1)
        b = y[:, 2:].mean(1)
        def corr(x, z):
            x, z = x - x.mean(), z - z.mean()
            den = np.linalg.norm(x) * np.linalg.norm(z) + 1e-12
            return float(np.clip(np.dot(x, z) / den, -1, 1))

        raw_r.append(corr(a, b))
        # residualize within each half vs [cu,cv,cu*cv]
        def resid_half(y_half, c_u, c_v):
            X = np.column_stack([c_u, c_v, c_u * c_v, np.ones(len(y_half))])
            coef, *_ = np.linalg.lstsq(X, y_half, rcond=None)
            return y_half - X @ coef

        cu_a, cv_a = cnt[:, :2, u].mean(1), cnt[:, :2, v].mean(1)
        cu_b, cv_b = cnt[:, 2:, u].mean(1), cnt[:, 2:, v].mean(1)
        ra = resid_half(a, cu_a, cv_a)
        rb = resid_half(b, cu_b, cv_b)
        perp_r.append(corr(ra, rb))
    raw_r = np.asarray(raw_r)
    perp_r = np.asarray(perp_r)
    return dict(
        raw_sync_r2v2_median=float(np.median(raw_r)),
        raw_sync_r2v2_p90=float(np.percentile(raw_r, 90)),
        sync_r2v2_perp_rate_prod_median=float(np.median(perp_r)),
        sync_r2v2_perp_rate_prod_p90=float(np.percentile(perp_r, 90)),
        n_pairs=300,
    )


def pair_stats(util_vals, exact_vals):
    util_vals = np.asarray(util_vals, np.float64)
    exact_vals = np.asarray(exact_vals, np.float64)
    bias = util_vals - exact_vals
    return dict(
        mean_util=float(util_vals.mean()),
        mean_exact=float(exact_vals.mean()),
        bias=float(bias.mean()),
        MAE=float(np.abs(bias).mean()),
        Pearson_r=float(pearsonr(util_vals, exact_vals)[0]),
        Spearman_r=float(spearmanr(util_vals, exact_vals).correlation),
        n=int(len(util_vals)),
    )


def main():
    t_all = time.time()
    report = dict(experiment="EXP118_TL_FINAL", ALLOW_KAGGLE_SUBMIT=False)
    assert "torch" not in sys.modules

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)

    # ═══════════════ AUDIT 1 ═══════════════
    log("Audit1 EXP114 Step-0 + standalone")
    r114 = json.loads((ROOT / "runs/exp114_dual_twin/REPORT_exp114_ml.json").read_text())
    refs = dict(
        T2_1_hS=42.04,
        T2_1_PNG=38.982,
        exp70_hS=25.37,
        exp70_PNG=22.520,
    )
    a1_rows = []

    def add_arm(section, task, arm, m1, m2):
        h1, h2 = m1.get("hybrid_S"), m2.get("hybrid_S")
        p1, p2 = m1.get("exact_PNG"), m2.get("exact_PNG")
        row = dict(
            section=section,
            task=task,
            arm=arm,
            m1_hS=h1,
            m2_hS=h2,
            mean_hS=None if h1 is None else mm(h1, h2),
            m1_PNG=p1,
            m2_PNG=p2,
            mean_PNG=None if (p1 is None or p2 is None) else mm(p1, p2),
        )
        a1_rows.append(row)

    for task, arms in r114["step0"].items():
        for arm, v in arms.items():
            add_arm("step0", task, arm, v["mice1"], v["mice2"])
    for task, arms in r114["master"].items():
        for arm in (
            "EXP114_Pois_Only",
            "EXP114_Quad_Only",
            "EXP114_Dual_STANDALONE",
            "EXP114_Dual+SigmaDrift",
            "EXP114_Dual+transfer",
            "Base_KRR_Dual",
        ):
            if arm in arms:
                add_arm("standalone", task, arm, arms[arm]["mice1"], arms[arm]["mice2"])
    # fill PNG means from png_summary where needed
    ps = r114.get("png_summary", {})
    report["audit1"] = dict(rows=a1_rows, refs=refs, png_summary=ps)

    # ═══════════════ AUDIT 2 ═══════════════
    log("Audit2 r_2v2 + visual + row-order")
    rng = np.random.default_rng(118)
    a2 = {"mice": {}, "visual": {}, "rep20": {}, "row_order": {}}
    # train s1 random 340 vs test task1 s1
    for m in MICE:
        e_tr = next(x for x in blocks if x["split"] == "train" and x["mouse"] == m and x["session"] == "session1")
        e_te = next(
            x
            for x in blocks
            if x.get("split") == "test" and x.get("task") == "task1" and x["mouse"] == m and x["session"] == "session1"
        )
        U = int(e_tr["n_units"])
        Xtr, _ = counts_GRUT(root / e_tr["path"], U, 2748, 4, by_target=True)
        Xte, ids_te = counts_GRUT(root / e_te["path"], U, 340, 20, by_target=False)
        # random 340 train glyphs R=4
        gix = rng.choice(2748, 340, replace=False)
        Xtr340 = Xtr[gix]
        # test R=4 subsample (first 4 reps) and R=20
        st_tr = unit_stats(Xtr340)
        st_te4 = unit_stats(Xte[:, :4])
        st_te20 = unit_stats(Xte)
        a2["mice"][m] = dict(train_s1_rand340_R4=st_tr, test_task1_s1_R4=st_te4, test_task1_s1_R20=st_te20)

        # 20×20 repeat homogeneity (centered + uncentered glyph-vector cosines)
        flat = Xte.reshape(340, 20, -1)

        def rep_pair_stats(center: bool):
            corrs_l, pair_mat = [], np.zeros((20, 20))
            for ra in range(20):
                for rb in range(ra + 1, 20):
                    A, B = flat[:, ra], flat[:, rb]
                    if center:
                        A, B = A - A.mean(0), B - B.mean(0)
                    num = (A * B).sum(1)
                    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12
                    c = float(np.mean(np.clip(num / den, -1, 1)))
                    corrs_l.append(c)
                    pair_mat[ra, rb] = pair_mat[rb, ra] = c
            corrs_a = np.asarray(corrs_l)
            mcr = np.array(
                [float(np.mean([pair_mat[r, rb] for rb in range(20) if rb != r])) for r in range(20)]
            )
            med = float(np.median(mcr))
            return dict(
                min=float(corrs_a.min()),
                p10=float(np.percentile(corrs_a, 10)),
                median=float(np.median(corrs_a)),
                max=float(corrs_a.max()),
                mean_corr_of_rep=mcr.tolist(),
                outlier_reps=[int(i) for i in range(20) if mcr[i] < med - 0.05],
            )

        cen = rep_pair_stats(True)
        unc = rep_pair_stats(False)
        a2["rep20"][m] = dict(n_pairs=190, centered=cen, uncentered=unc, outlier_reps=cen["outlier_reps"])

    # visual variance
    pics = np.load(root / "train/pictures.npz")["images"]
    bank = (pics >= 128).astype(np.float64)
    cand = load_cand_bits().astype(np.float64) / 255.0  # 340,64,64 in {0,1}
    if cand.max() > 1.5:
        cand = (cand >= 128).astype(np.float64)
    else:
        cand = (cand > 0.5).astype(np.float64)
    F_train = rich_features(bank)
    F_cand = rich_features(cand)
    g340 = rng.choice(2748, 340, replace=False)
    a2["visual"] = dict(
        train_2748_trace_var=float(F_train.var(0).sum()),
        train_rand340_trace_var=float(F_train[g340].var(0).sum()),
        CAND_BITS_340_trace_var=float(F_cand.var(0).sum()),
        train_2748_mean_pw_cosdist=pairwise_cos_dist(F_train),
        train_rand340_mean_pw_cosdist=pairwise_cos_dist(F_train[g340]),
        CAND_BITS_mean_pw_cosdist=pairwise_cos_dist(F_cand),
    )

    # cross-block row order
    checks = [
        ("T1_s1_vs_s2_m1", ("test", "task1", "mice1", "session1"), ("test", "task1", "mice1", "session2")),
        ("T1_s1_m1_vs_m2", ("test", "task1", "mice1", "session1"), ("test", "task1", "mice2", "session1")),
        ("T2_m1_vs_m2_s5", ("test", "task2", "mice1", "session5"), ("test", "task2", "mice2", "session5")),
        ("T3_s1_vs_s2_m1", ("test", "task3", "mice1", "session1"), ("test", "task3", "mice1", "session2")),
        ("T3_s1_m1_vs_m2", ("test", "task3", "mice1", "session1"), ("test", "task3", "mice2", "session1")),
    ]
    for name, a, b in checks:
        ea = next(
            x
            for x in blocks
            if x.get("split") == a[0] and x.get("task") == a[1] and x["mouse"] == a[2] and x["session"] == a[3]
        )
        eb = next(
            x
            for x in blocks
            if x.get("split") == b[0] and x.get("task") == b[1] and x["mouse"] == b[2] and x["session"] == b[3]
        )
        sa, ida = total_spikes_rows(root / ea["path"], int(ea["n_units"]))
        sb, idb = total_spikes_rows(root / eb["path"], int(eb["n_units"]))
        n = min(len(sa), len(sb))
        c = float(np.corrcoef(sa[:n], sb[:n])[0, 1])
        a2["row_order"][name] = dict(
            sample_ids_A=list(map(str, ida[:2])),
            sample_ids_B=list(map(str, idb[:2])),
            corr_total_spikes=c,
            n=n,
            aligned=bool(c > 0.3),
            independently_shuffled=bool(abs(c) < 0.05),
        )
    report["audit2"] = a2

    # ═══════════════ AUDIT 3 ═══════════════
    log("Audit3 util vs exact OCF")
    snips = []
    snips += print_snip(ROOT / "scripts/exp32_expected_ocf.py", "def image_utility", 8, "image_utility")
    snips += print_snip(ROOT / "scripts/exp32_expected_ocf.py", "def decode", 5, "decode P@util.T")
    snips += print_snip(ROOT / "scripts/exp70_union_reranker.py", "u = np.load(RUNS", 5, "exp70 util load")
    # T2_1 / recent decode path
    snips += print_snip(ROOT / "scripts/run_exp114_ml_final.py", "CTX.util = np.asarray", 3, "EXP114 util=utility_f0")
    snips += print_snip(ROOT / "scripts/run_exp114_ml_final.py", "pred_loc = (P @ util.T).argmax(1)", 2, "P@util.T")

    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"].astype(np.float64)
    util_meta = dict(
        path="runs/exp40_expected_utility/utility_f0.npy",
        shape=list(util.shape),
        diag_mean=float(np.diag(util).mean()),
        offdiag_mean=float(util[np.triu_indices(util.shape[0], 1)].mean()),
        max_abs_asym=float(np.max(np.abs(util - util.T))),
        note="exp70/T2_1/EXP114 decode use utility_f0 (2408 fold-0 seen); image_utility() loads hybrid_exact 2748",
    )
    S_meta = dict(
        path=".cache_tmp/hybrid_exact_ocf_2748.npz",
        shape=list(S.shape),
        diag_mean=float(np.diag(S).mean()),
        offdiag_mean=float(S[np.triu_indices(2748, 1)].mean()),
        max_abs_asym=float(np.max(np.abs(S - S.T))),
    )

    # merge memos
    Ii, Jj, Vv = [], [], []
    for src in (
        ROOT / "runs/exp50_reliable_time/pairs.npz",
        ROOT / ".cache_tmp/exp114_dual_twin/exact_pair_ocf_memo_exp114.npz",
        ROOT / ".cache_tmp/exp112_aligned9u_twin/exact_pair_ocf_memo_exp112.npz",
    ):
        if not src.exists():
            continue
        z = np.load(src)
        Ii.append(z["i"].astype(np.int64))
        Jj.append(z["j"].astype(np.int64))
        Vv.append(z["v"].astype(np.float64))
    I = np.concatenate(Ii)
    J = np.concatenate(Jj)
    V = np.concatenate(Vv)
    # unique last-write
    key = I.astype(np.int64) * 2748 + J
    _, uniq = np.unique(key, return_index=True)
    I, J, V = I[uniq], J[uniq], V[uniq]
    off = I != J
    I, J, V = I[off], J[off], V[off]

    id_to_loc = {int(g): i for i, g in enumerate(ids)}
    # util-indexed pairs (both in fold0 seen)
    mask_u = np.array([(int(i) in id_to_loc and int(j) in id_to_loc) for i, j in zip(I, J)])
    Iu, Ju, Vu = I[mask_u], J[mask_u], V[mask_u]
    Uij = np.array([util[id_to_loc[int(i)], id_to_loc[int(j)]] for i, j in zip(Iu, Ju)], np.float64)

    # Random util<25
    rng3 = np.random.default_rng(118)
    low = Uij < 25
    ix_rand = np.flatnonzero(low)
    assert len(ix_rand) >= 2500, len(ix_rand)
    pick_r = rng3.choice(ix_rand, 2500, replace=False)
    # Top20 confusable in util
    # for each i, top20 neighbors j≠i
    top_mask = np.zeros(len(Uij), dtype=bool)
    # build neighbor set from util
    neighbors = {}
    for i_loc in range(2408):
        row = util[i_loc].copy()
        row[i_loc] = -np.inf
        neighbors[i_loc] = set(np.argpartition(-row, 20)[:20].tolist())
    for k, (i, j) in enumerate(zip(Iu, Ju)):
        li, lj = id_to_loc[int(i)], id_to_loc[int(j)]
        if lj in neighbors[li]:
            top_mask[k] = True
    ix_top = np.flatnonzero(top_mask)
    assert len(ix_top) >= 2500, len(ix_top)
    pick_t = rng3.choice(ix_top, 2500, replace=False)

    # Also hybrid S on same global pairs (for random/top using S)
    # For hybrid audit use global I,J,V and S[i,j]
    Sij = S[I, J]
    # random from S util-proxy: S<25
    lowS = Sij < 25
    pick_rS = rng3.choice(np.flatnonzero(lowS), 2500, replace=False)
    # top20 in S
    neighS = {}
    for i in range(2748):
        row = S[i].copy()
        row[i] = -np.inf
        neighS[i] = set(np.argpartition(-row, 20)[:20].tolist())
    topS = np.array([int(j) in neighS[int(i)] for i, j in zip(I, J)])
    pick_tS = rng3.choice(np.flatnonzero(topS), 2500, replace=False)

    util_audit = dict(
        Random_Pairs=pair_stats(Uij[pick_r], Vu[pick_r]),
        Top20_Confusable_Pairs=pair_stats(Uij[pick_t], Vu[pick_t]),
    )
    hybrid_audit = dict(
        Random_Pairs=pair_stats(Sij[pick_rS], V[pick_rS]),
        Top20_Confusable_Pairs=pair_stats(Sij[pick_tS], V[pick_tS]),
    )

    # 50-pair asymmetry
    pix = ((pics >= 128) * 255).astype(np.uint8)
    # 25 random + 25 top20 from global off-diag
    pick_asym = np.concatenate(
        [
            rng3.choice(np.flatnonzero(lowS), 25, replace=False),
            rng3.choice(np.flatnonzero(topS), 25, replace=False),
        ]
    )
    sij, sji = [], []
    t_ocf = time.time()
    for k in pick_asym:
        i, j = int(I[k]), int(J[k])
        pi = pix[i].astype(np.float64) / 255.0
        pj = pix[j].astype(np.float64) / 255.0
        ti = (pix[i] >= 128).astype(np.float64)
        tj = (pix[j] >= 128).astype(np.float64)
        sij.append(float(score_image(pi, tj)))
        sji.append(float(score_image(pj, ti)))
    sij, sji = np.asarray(sij), np.asarray(sji)
    asym = np.abs(sij - sji)
    # direction: util[pred,gt] should match score(pred,gt)=s_ij for pred=i,gt=j
    # compare util/S at (i,j) vs s_ij and (j,i) vs s_ij
    S_ij = S[I[pick_asym], J[pick_asym]]
    S_ji = S[J[pick_asym], I[pick_asym]]
    mae_Sij = float(np.mean(np.abs(S_ij - sij)))
    mae_Sji = float(np.mean(np.abs(S_ji - sij)))
    direction = "util[pred,gt]=score(pred,gt) → P@util.T CORRECT" if mae_Sij <= mae_Sji else "TRANSPOSE_SUSPECT"
    wrong_transpose = mae_Sij > mae_Sji + 0.5
    asym_report = dict(
        n=50,
        mean_abs_sij_sji=float(asym.mean()),
        max_abs_sij_sji=float(asym.max()),
        mae_Sij_vs_sij=mae_Sij,
        mae_Sji_vs_sij=mae_Sji,
        direction=direction,
        wrong_transpose=bool(wrong_transpose),
        ocf_wall=time.time() - t_ocf,
    )
    report["audit3"] = dict(
        snips=snips,
        util_meta=util_meta,
        hybrid_S_meta=S_meta,
        util_f0_vs_exact=util_audit,
        hybrid_S_vs_exact=hybrid_audit,
        asymmetry=asym_report,
    )

    # ═══════════════ AUDIT 4 ═══════════════
    log("Audit4 2ms synchrony")
    a4 = {}
    for m in MICE:
        e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == m and x["session"] == "session1")
        U = int(e["n_units"])
        B = build_B_2ms(root / e["path"], U)
        a4[m] = sync_probe(B)
        log(f"{m} sync p90_perp={a4[m]['sync_r2v2_perp_rate_prod_p90']:.4f}")
    report["audit4"] = a4

    wall = time.time() - t_all
    # triggers
    top20 = util_audit["Top20_Confusable_Pairs"]
    UTIL_FIX_LIVE = bool(top20["Spearman_r"] < 0.80 or abs(top20["bias"]) > 3.0 or wrong_transpose)
    SYNC_2MS_LIVE = bool(
        a4["mice1"]["sync_r2v2_perp_rate_prod_p90"] >= 0.025
        or a4["mice2"]["sync_r2v2_perp_rate_prod_p90"] >= 0.025
    )
    outlier_any = any(len(a2["rep20"][m]["outlier_reps"]) > 0 for m in MICE)
    # Pure repeat-level F defect: test R4 F << train F while R20 F recovers (≥1.3× R4)
    f_tr = mm(a2["mice"]["mice1"]["train_s1_rand340_R4"]["F_ratio"], a2["mice"]["mice2"]["train_s1_rand340_R4"]["F_ratio"])
    f_te4 = mm(a2["mice"]["mice1"]["test_task1_s1_R4"]["F_ratio"], a2["mice"]["mice2"]["test_task1_s1_R4"]["F_ratio"])
    f_te20 = mm(a2["mice"]["mice1"]["test_task1_s1_R20"]["F_ratio"], a2["mice"]["mice2"]["test_task1_s1_R20"]["F_ratio"])
    pure_rep_F = bool(f_tr > 1.5 * f_te4 and f_te20 >= 1.3 * f_te4)
    T1_ANOMALY_ACTIONABLE = bool(outlier_any or pure_rep_F)

    triggers = dict(
        UTIL_FIX_LIVE=UTIL_FIX_LIVE,
        SYNC_2MS_LIVE=SYNC_2MS_LIVE,
        T1_ANOMALY_ACTIONABLE=T1_ANOMALY_ACTIONABLE,
    )
    report["wall"] = wall
    report["triggers"] = triggers
    assert wall < 120, f"wall {wall:.1f}s exceeded soft cap"  # hard intent 60; allow brief overrun then still report
    outp = OUT / "REPORT_exp118_tl.json"
    outp.write_text(json.dumps(clean(report), indent=2))

    # ─── PRINT TABLES ONLY ───
    print("\n=== Audit 1: EXP114 Step-0 & Standalone ===", flush=True)
    print("section | task | arm | m1_hS / m2_hS / mean | m1_PNG / m2_PNG / mean", flush=True)
    for row in a1_rows:
        def fmt(x):
            return "nan" if x is None else f"{x:.3f}"

        print(
            f"{row['section']:11s} | {row['task']:10s} | {row['arm']:32s} | "
            f"{fmt(row['m1_hS'])} / {fmt(row['m2_hS'])} / {fmt(row['mean_hS'])} | "
            f"{fmt(row['m1_PNG'])} / {fmt(row['m2_PNG'])} / {fmt(row['mean_PNG'])}",
            flush=True,
        )
    print(
        f"refs: T2_1 hS/PNG={refs['T2_1_hS']:.2f}/{refs['T2_1_PNG']:.3f} | "
        f"exp70 hS/PNG={refs['exp70_hS']:.2f}/{refs['exp70_PNG']:.3f} | "
        f"png_summary exp114 T3/T2={ps.get('exp114_T3'):.3f}/{ps.get('exp114_T2'):.3f} "
        f"base_dual={ps.get('base_dual_T3'):.3f}/{ps.get('base_dual_T2'):.3f}",
        flush=True,
    )

    print("\n=== Audit 2: train vs test/task1 + row-order ===", flush=True)
    print(
        "mouse | split | var_b | var_w | F | r_2v2 | unc_cos | cen_cos | mean_rate",
        flush=True,
    )
    for m in MICE:
        for split, key in (
            ("train_rand340_R4", "train_s1_rand340_R4"),
            ("test_t1_R4", "test_task1_s1_R4"),
            ("test_t1_R20", "test_task1_s1_R20"),
        ):
            st = a2["mice"][m][key]
            print(
                f"{m} | {split:18s} | {st['var_between']:.4f} | {st['var_within']:.4f} | "
                f"{st['F_ratio']:.3f} | {st['r_2v2']:.4f} | {st['uncentered_cos']:.4f} | "
                f"{st['centered_cos']:.4f} | {st['mean_rate']:.3f}",
                flush=True,
            )
    v = a2["visual"]
    print(
        f"visual_var: train2748_tr={v['train_2748_trace_var']:.1f} rand340_tr={v['train_rand340_trace_var']:.1f} "
        f"CAND_tr={v['CAND_BITS_340_trace_var']:.1f} | cosdist train/rand340/CAND="
        f"{v['train_2748_mean_pw_cosdist']:.4f}/{v['train_rand340_mean_pw_cosdist']:.4f}/{v['CAND_BITS_mean_pw_cosdist']:.4f}",
        flush=True,
    )
    for m in MICE:
        r20 = a2["rep20"][m]
        c, u = r20["centered"], r20["uncentered"]
        print(
            f"20x20 {m} centered: min/p10/med/max={c['min']:.4f}/{c['p10']:.4f}/{c['median']:.4f}/{c['max']:.4f} "
            f"outliers={c['outlier_reps']}",
            flush=True,
        )
        print(
            f"20x20 {m} uncentered: min/p10/med/max={u['min']:.4f}/{u['p10']:.4f}/{u['median']:.4f}/{u['max']:.4f} "
            f"outliers={u['outlier_reps']}",
            flush=True,
        )
    for name, row in a2["row_order"].items():
        print(
            f"row_order {name}: idsA={row['sample_ids_A']} idsB={row['sample_ids_B']} "
            f"corr={row['corr_total_spikes']:.4f} shuffled={row['independently_shuffled']} aligned={row['aligned']}",
            flush=True,
        )

    print("\n=== Audit 3: util source + 5k-pair + asymmetry ===", flush=True)
    print(f"util: {util_meta}", flush=True)
    print(f"hybrid_S: {S_meta}", flush=True)
    for label, block in (("util_f0", util_audit), ("hybrid_S", hybrid_audit)):
        for part, st in block.items():
            print(
                f"{label} {part}: mean_util={st['mean_util']:.3f} mean_exact={st['mean_exact']:.3f} "
                f"bias={st['bias']:+.3f} MAE={st['MAE']:.3f} Pearson={st['Pearson_r']:.4f} Spearman={st['Spearman_r']:.4f}",
                flush=True,
            )
    print(
        f"asymmetry50: mean|sij-sji|={asym_report['mean_abs_sij_sji']:.4f} max={asym_report['max_abs_sij_sji']:.4f} "
        f"mae_Sij={mae_Sij:.3f} mae_Sji={mae_Sji:.3f} → {direction}",
        flush=True,
    )

    print("\n=== Audit 4: 2ms cross-unit synchrony ===", flush=True)
    print("mouse | raw_med / raw_p90 | perp_med / perp_p90", flush=True)
    for m in MICE:
        s = a4[m]
        print(
            f"{m} | {s['raw_sync_r2v2_median']:.4f} / {s['raw_sync_r2v2_p90']:.4f} | "
            f"{s['sync_r2v2_perp_rate_prod_median']:.4f} / {s['sync_r2v2_perp_rate_prod_p90']:.4f}",
            flush=True,
        )

    print(f"\nwall={wall:.2f}s", flush=True)
    print(
        f"TRIGGERS: UTIL_FIX_LIVE={UTIL_FIX_LIVE} SYNC_2MS_LIVE={SYNC_2MS_LIVE} "
        f"T1_ANOMALY_ACTIONABLE={T1_ANOMALY_ACTIONABLE}",
        flush=True,
    )
    print("STOP ALLOW_KAGGLE_SUBMIT=False", flush=True)
    print(f"wrote {outp}", flush=True)
    if wall > 60:
        print(f"WARNING: wall {wall:.1f}s > 60s target", flush=True)


if __name__ == "__main__":
    main()
