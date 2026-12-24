"""EXP144 fold 0 standalone anchor-based calibration, with strict inner gates."""
import hashlib
import inspect
import json
import time
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.linalg import solve
from scripts.exp32_expected_ocf import posterior
from scripts.exp40_portable import corrected_utility
from scripts.exp50_temporal_filters import time_bank
from siclink.exp95_s1.hooks import S1Hooks, build_locked_logits_s1, split_half_reliability, unit_w_dead
from siclink.exp95a_core.folds import CACHE as FCACHE, load_fold_ids
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

PATHS = load_paths()
OUT = PATHS.runs / "exp144_t2_loo_adapt"
MASTER = PATHS.root / ".cache_tmp/exp121_master"
MICE = ("mice1", "mice2")
N = 2408
TAU_BASE = .17


@dataclass(frozen=True)
class Config:
    fraction: float
    p_min: float
    ridge: float
    rank: int
    damping: float
    tau: float


def ridge_loo(x, y, w, ridge):
    a = (x.T * w) @ x + ridge * np.eye(x.shape[1])
    v = solve(a, x.T, assume_a="pos").T
    full = v.T @ (w[:, None] * y)
    h = w * np.einsum("ij,ij->i", x, v)
    assert float(h.max()) < .99
    delta = (w / (1-h))[:, None] * (y - x @ full)
    return full, v, delta, h


def unit_ridge():
    rng = np.random.default_rng(144)
    x, y = (rng.standard_normal((200, 120)) for _ in range(2))
    w = rng.uniform(.1, 1., 200)
    lam = 2.
    full, v, delta, h = ridge_loo(x, y, w, lam)
    err = []
    for i in rng.choice(len(x), 15, replace=False):
        wm = w.copy()
        wm[i] = 0.
        brute = solve((x.T * wm) @ x + lam * np.eye(120), (x.T * wm) @ y, assume_a="pos")
        loo = full - np.outer(v[i], delta[i])
        np.testing.assert_allclose(loo, brute, rtol=0, atol=1e-6)
        err.append(float(np.max(np.abs(loo-brute))))
    return dict(max_coefficient_error=max(err), leverage_max=float(h.max()))


def load_only(mouse, day, ids):
    # Read the frozen spike-count cache without a cache-building fallback.
    with np.load(MASTER / f"raw_train_{mouse}_{day}.npz") as z:
        return z["X"][ids].astype(np.float32)


def prepare(mouse, source, target, kernel):
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in source]
    encoded = [time_bank(x, p) for x, p in zip(source, profiles)]
    fit, days = map(list, zip(*encoded))
    q, y = time_bank(target, np.mean(profiles, axis=0))
    q = q.reshape(*q.shape[:2], y.shape[2], -1)
    proto = np.mean([x.reshape(*x.shape[:2], y.shape[2], -1).sum(-1).mean(1) for x in fit], axis=0)
    hooks = S1Hooks(beta_target_within=0. if mouse == "mice1" else .15, gamma_krr=.96)
    return fit, days, q, y, proto, kernel, hooks


def anchors(p, cfg):
    maxp = p.max(1)
    margin = maxp - np.partition(p, -2, axis=1)[:, -2]
    label = p.argmax(1)
    order = np.lexsort((label, -maxp, -margin))
    seen, rows = set(), []
    for row in order:
        if maxp[row] < cfg.p_min or label[row] in seen:
            continue
        rows.append(row)
        seen.add(label[row])
        if len(rows) == round(len(p) * cfg.fraction):
            break
    assert len(rows) >= 8, f"Only {len(rows)} anchors qualified"
    rows = np.asarray(rows)
    return rows, label[rows], maxp[rows].astype(np.float64)


def affine_loo(x, z, weight, ridge):
    values = np.stack((np.ones_like(x), x, z, x*x, x*z, z*z), axis=1)
    individual = weight[:, None, None] * values
    stats = individual.sum(0)
    both = np.concatenate([stats[None], stats[None]-individual], axis=0)
    mass, ax, az, axx, axz, azz = both.transpose(1, 0, 2)
    mx, mz = ax/mass, az/mass
    vx = np.maximum(axx - ax*mx, 0)
    vz = np.maximum(azz - az*mz, 0)
    cov = axz - ax*mz
    slope = np.clip((cov + ridge) / (vx + ridge), .2, 3.)
    corr = np.maximum(cov, 0) / np.maximum(np.sqrt(vx*vz), 1e-8)
    return slope, mz-slope*mx, np.sqrt(.25 + .75*np.clip(corr, 0, 1))


def adapt_bank(q, y, proto, rows, label, weight, cfg):
    if cfg.damping == 0:
        return q, y, 0.
    scale = np.maximum(proto.std(0), .15)
    x = q.sum(-1).mean(1)[rows] / scale
    z = proto[label] / scale
    slope, bias, reliability = affine_loo(x, z, weight, cfg.ridge)
    width = len(scale)
    lookup = np.zeros(len(q), dtype=int)
    lookup[rows] = np.arange(1, len(rows)+1)

    # The source-only basis fixes the low-rank subspace before any row deletion.
    proj = None
    if cfg.rank:
        core = (proto - proto.mean(0))/scale
        _, axes = np.linalg.eigh(core.T @ core)
        proj = axes[:, -cfg.rank:]
        design = np.column_stack((x, np.ones(len(x))))
        change, influence, residual, h = ridge_loo(design, (z - x) @ proj, weight, cfg.ridge)
        correction = change[:-1] @ proj.T
        np.fill_diagonal(correction, 0.)
        loo_output = residual @ proj.T
    else:
        h = np.zeros(len(rows))

    def apply(bank):
        raw = bank.transpose(0, 1, 3, 2).astype(np.float64) / scale
        profile = 1. / raw.shape[2]
        corrected = raw*slope[lookup, None, None, :] + profile*bias[lookup, None, None, :]
        if proj is not None:
            corrected += raw @ correction
            direction = influence[:, :-1]
            shift = np.einsum("nrbu,nu->nrb", raw[rows], direction)[..., None] * loo_output[:, None, None, :]
            shift -= raw[rows] * (direction*loo_output)[:, None, None, :]
            corrected[rows] -= shift
        # Exact per-anchor deletion applies to slope, bias, mixing, and reliability.
        corrected *= reliability[lookup, None, None, :]
        combined = np.maximum((1-cfg.damping)*raw + cfg.damping*corrected, 0.) * scale
        return combined.astype(np.float32).transpose(0,1,3,2)

    return apply(q).astype(np.float32), apply(y).astype(np.float32), float(h.max())


def standalone(prep, init_p, cfg, rounds):
    fit, days, q, y, proto, kernel, hooks = prep
    # Use a label-free reduction order, so float32 reductions and Sinkhorn
    # produce identical scores for any incoming query-row permutation.
    keys = [hashlib.sha256(q[i].tobytes()+y[i].tobytes()+init_p[i].tobytes()).digest()
            for i in range(len(q))]
    order = np.argsort(np.asarray(keys, dtype="S32"), kind="stable")
    inverse = np.argsort(order)
    q, y, p = q[order], y[order], init_p[order]
    for t in range(rounds):
        rows, labels, weights = anchors(p, cfg)
        qa, ya, h = adapt_bank(q, y, proto, rows, labels, weights, cfg)
        # Native T2_1 view calls gain_ll on aligned counts and combines the Gaussian
        # evidence. Native GEVP score_time_gamma uses the same source fit and kernels.
        logits = build_locked_logits_s1(fit, days, qa.reshape(*qa.shape[:2], -1), ya, kernel, hooks)
        p = posterior(logits, cfg.tau)
        yield logits[inverse], p[inverse], (order[rows], labels, h)


def metrics(logits, p, U, U43, truth):
    n = len(truth)
    pred = (p @ U.T).argmax(1)
    pred43 = (p @ U43.T).argmax(1)
    ranks = (logits > logits[np.arange(n), truth][:, None]).sum(1)
    return dict(pre_top1=float((logits.argmax(1)==truth).mean()), pre_r20=float((ranks<20).mean()),
                pre_r100=float((ranks<100).mean()), post_top1=float((p.argmax(1)==truth).mean()),
                unique=int(len(np.unique(pred))), med_row_std=float(np.median(logits.std(1))),
                utility_f0=float(U[pred,truth].mean()), utility_exp43=float(U43[pred43,truth].mean()))


def save(report, start):
    report["wall_s"] = time.monotonic()-start
    p = OUT / "REPORT_exp144.json"
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    tmp.replace(p)


def main():
    assert not ALLOW_KAGGLE_SUBMIT
    assert (FCACHE/"fold0_ids.npz").is_file()
    split = load_fold_ids(0)
    s1, s2, s3 = split.train_sessions
    outer = split.heldout_session
    assert [s1,s2,s3,outer] == [f"session{i}" for i in range(1,5)]
    assert {s1,s2}.isdisjoint({s3,outer}) and s3 != outer
    start = time.monotonic()
    ids = split.seen
    assert len(ids)==N and len(np.unique(ids))==N
    U = np.load(PATHS.runs/"exp40_expected_utility/utility_f0.npy")
    with np.load(PATHS.runs/"exp43_matrix_completion/correction_f0.npz") as z:
        U43 = corrected_utility(U, dict(z))
    with np.load(PATHS.root/".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True) as z:
        kernel = dict(z)
    OUT.mkdir(exist_ok=True, parents=True)
    print(inspect.getsource(ridge_loo)+inspect.getsource(standalone), flush=True)
    report = dict(ALLOW_KAGGLE_SUBMIT=False, tag="TRANSDUCTIVE", fold=0, outer_loaded=False,
                  tests={}, anchor_precision={}, status="inner", tune=[],
                  protocol="Frozen inner T2_1 initializer (EXP121 cache v2); no EXP122B term included in the candidate. Standalone hooked_view + score_time_gamma. Diagonal weighted ridge with exact LOO anchor statistics; rank-limited regularized cross-unit residual in a source-only basis with Sherman-Morrison deletion. Reliability from per-unit weighted anchor correlation, with each anchor's statistics excluded for its query. Corrections use the actual latency-aligned counts and temporal basis.")
    report["tests"]["weighted_ridge_loo"] = unit_ridge()
    prep, initial = {}, {}
    for mouse in MICE:
        L = np.load(MASTER/f"t2_inner_f0_{mouse}_v2.npy")
        p = posterior(L, TAU_BASE)
        initial[mouse] = p
        labels, conf = p.argmax(1), p.max(1)
        margin = conf - np.partition(p, -2, axis=1)[:, -2]
        order = np.lexsort((labels, -conf, -margin))
        report["anchor_precision"][mouse] = {}
        for fraction in (.05,.10,.15,.25,.40,1.):
            rows = order[:round(fraction*N)]
            report["anchor_precision"][mouse][str(fraction)] = dict(
                n=len(rows), precision=float((labels[rows]==rows).mean()),
                utility=float(U[labels[rows],rows].mean()), minimum_p=float(conf[rows].min()),
            )
    p1, p2 = (report["anchor_precision"][m]["0.15"]["precision"] for m in MICE)
    report["anchor_gate_pass"] = p1 >= .55 or p2 >= .35
    save(report,start)
    print("Inner anchor precision, sorted by margin",report["anchor_precision"],flush=True)
    if not report["anchor_gate_pass"]:
        report["status"] = "KILL_INNER_ANCHOR_GATE"
        save(report,start)
        assert report["anchor_gate_pass"], (p1,p2)
    for mouse in MICE:
        prep[mouse] = prepare(mouse, [load_only(mouse,s,ids)[:, :3] for s in (s1,s2)], load_only(mouse,s3,ids), kernel)
    truth = np.arange(N)
    # Prespecified compact joint screen. Every parameter varies on inner s3.
    configs = [
        Config(.05,.10,16,12,.75,.17), Config(.10,.10,32,24,.75,.17),
        Config(.15,.10,32,12,1.,.22), Config(.10,.15,64,12,1.,.17),
    ]
    for cfg in configs:
        values = [{},{}]
        for m in MICE:
            for t,(L,p,_) in enumerate(standalone(prep[m],initial[m],cfg,2)):
                values[t][m] = metrics(L,p,U,U43,truth)["utility_f0"]
        for t, v in enumerate(values, 1):
            report["tune"].append(dict(config=cfg.__dict__, iterations=t, mice=v, mean=float(np.mean(list(v.values())))))
        save(report,start)
        print("Inner",cfg,values,flush=True)
    selected = max(report["tune"], key=lambda r:r["mean"])
    cfg = Config(**selected["config"])
    report["inner_lock"] = selected
    save(report,start)
    print("Inner lock",selected,flush=True)
    for m in MICE:
        fit, days, q, y, proto, _, _ = prep[m]
        r, lab, w = anchors(initial[m],cfg)
        qa, ya, _ = adapt_bank(q,y,proto,r,lab,w,replace(cfg,damping=0.))
        np.testing.assert_array_equal(q,qa)
        np.testing.assert_array_equal(y,ya)
        perm = np.random.default_rng(144).permutation(N)
        shuffled_prep = (fit, days, q[perm], y[perm], *prep[m][4:])
        a = next(standalone(prep[m],initial[m],cfg,1))[0]
        b = next(standalone(shuffled_prep,initial[m][perm],cfg,1))[0]
        np.testing.assert_allclose(a[perm], b, atol=1e-4, rtol=0)
        report["tests"].setdefault("row_permutation_max_abs",{})[m] = float(np.max(np.abs(a[perm]-b)))
    report["tests"]["eta0_feature_identity"] = True
    save(report,start)
    neg = report["tests"]["shuffled_init"] = {}
    for m in MICE:
        shuffle = np.random.default_rng(1440+int(m[-1])).permutation(N)
        neg[m] = []
        for L,p,_ in standalone(prep[m],initial[m][shuffle],cfg,2):
            val = metrics(L,p,U,U43,truth)
            val["pass"] = val["post_top1"] < .003 and val["utility_f0"] <= 14.5
            neg[m].append(val)
        save(report,start)
    report["tests"]["shuffled_init_pass"] = all(x["pass"] for rows in neg.values() for x in rows)
    if not report["tests"]["shuffled_init_pass"]:
        report["status"] = "KILL_SHUFFLED_INIT"
        save(report,start)
        print("Shuffled initialization",neg,flush=True)
        assert report["tests"]["shuffled_init_pass"], "Inner shuffled-initializer control did not meet chance and utility cutoffs"

    report["status"] = "outer"
    save(report,start)
    outer_main(report, start, ids, U, U43, kernel, cfg, (s1,s2,s3), outer)


def outer_main(report, start, ids, U, U43, kernel, cfg, sources, outer):
    from scripts.exp32_gaussian import add_evidence

    truth = np.arange(N)
    rows, predictions = {}, {}
    expected_pre = {"mice1": (.1516,46.24), "mice2": (.0689,31.47)}
    for mouse in MICE:
        with np.load(MASTER/f"t2_f0_{mouse}.npz") as z:
            rebuilt = add_evidence(add_evidence(z["l_view"],z["l_time"],.75).astype(np.float32), z["match"], .15).astype(np.float32)
            np.testing.assert_array_equal(rebuilt,z["L_base"])
        p = posterior(rebuilt,TAU_BASE)
        baseline = metrics(rebuilt,p,U,U43,truth)
        pre, util = expected_pre[mouse]
        np.testing.assert_allclose([baseline["pre_top1"],baseline["utility_f0"]],[pre,util],atol=1e-3,rtol=0)
        rows[mouse] = {"Base_T2_1":baseline}
        predictions[mouse] = {"Base_T2_1":(p @ U.T).argmax(1), "Base_exp43":(p @ U43.T).argmax(1)}
        report["tests"].setdefault("cached_t21_identity",{})[mouse] = baseline
    save(report,start)
    for mouse in MICE:
        with np.load(MASTER/f"t2_f0_{mouse}.npz") as z:
            p = posterior(z["L_base"],TAU_BASE)
        prepared = prepare(mouse, [load_only(mouse,s,ids)[:, :3] for s in sources], load_only(mouse,outer,ids), kernel)
        report["outer_loaded"] = True
        r,l,_ = anchors(p,cfg)
        rows[mouse]["anchor_precision"] = float((r==l).mean())
        runs = [
            ("Arm_A_LOO_PerUnit_Affine",replace(cfg,rank=0),1,p),
            ("Arm_B_LOO_CrossUnit_LowRank",cfg,1,p),
            ("Arm_C_LOO_CrossUnit_Iter2",cfg,2,p),
            ("NegCtrl_ShuffledInit_Iter2",cfg,2,p[np.random.default_rng(144).permutation(N)]),
        ]
        for name, config, rounds, p0 in runs:
            ls, post, _ = list(standalone(prepared,p0,config,rounds))[-1]
            rows[mouse][name] = metrics(ls,post,U,U43,truth)
            predictions[mouse][name] = (post @ U.T).argmax(1)
        report["outer"] = rows
        save(report,start)
    names = [k for k in rows[MICE[0]] if k.startswith("Arm")]
    def delta(arm, m):
        return rows[m][arm]["utility_f0"]-rows[m]["Base_T2_1"]["utility_f0"]
    best = max(names,key=lambda k:np.mean([delta(k,m) for m in MICE]))
    if np.mean([delta(best,m) for m in MICE]) < 1.5 or min(delta(best,m) for m in MICE)<=0 or any(rows[m]["NegCtrl_ShuffledInit_Iter2"]["utility_f0"]>14.5 for m in MICE):
        report["status"] = "KILL_OUTER_UTILITY"
        save(report,start)
        return
    pix = (np.load(PATHS.official/"train/pictures.npz")["images"]>=128).astype(np.uint8)*255
    memo = ExactPairOCFMemo(MASTER/"memo_t2_f0_run2b.npz")
    memo.path = OUT/"exact_pairs.npz"
    exact = {}
    for arm in ("Base_T2_1","Base_exp43",best):
        exact[arm] = np.stack([eval_ocf_closed_bank(ids[predictions[m][arm]], ids, pix, memo, n_workers=4) for m in MICE])
    report["exact"] = {arm:dict(per_mouse=v.mean(1).tolist(),mean=float(v.mean())) for arm,v in exact.items()}
    paired = paired_sample_bootstrap_z(exact[best].mean(0),exact["Base_T2_1"].mean(0),seed=144)
    report["paired"] = paired
    dv = (exact[best]-exact["Base_T2_1"]).mean(1)
    report["status"] = "KILL_EXACT"
    if min(dv)>0 and paired["delta_mean"]>=.8:
        report["status"] = "MODEST_SIGNAL"
        if exact[best].mean()>=42. and paired["z"]>=4 and paired["delta_mean"]>=3:
            report["status"] = "LEAP_CANDIDATE"
    save(report,start)


if __name__ == "__main__":
    main()
