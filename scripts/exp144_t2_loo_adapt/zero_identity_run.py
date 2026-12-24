"""EXP144 follow-up: direct T2 anchor maps with no fixed identity component."""
import hashlib
import json
import time
from dataclasses import asdict

import numpy as np

from scripts.exp144_t2_loo_adapt import run as original
from scripts.exp32_expected_ocf import posterior
from scripts.exp40_portable import corrected_utility
from siclink.exp95_s1.hooks import build_locked_logits_s1
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z

OUT = original.OUT / "zero_identity"
CONFIGS = (
    original.Config(.05,.12,8,12,1.,.17),
    original.Config(.10,.10,16,24,1.,.17),
    original.Config(.15,.10,32,24,1.,.17),
    original.Config(.20,.08,64,36,1.,.22),
)
NULL_TOP1 = .003
NULL_UTILITY = 14.5


def direct_banks(q, y, proto, rows, labels, weights, cfg):
    """Fit source activity directly in a source-only basis, never to an identity residual."""
    assert cfg.damping == 1. and cfg.rank > 0
    rate_mean = proto.mean(0, dtype=np.float64)
    scale = np.maximum(proto.std(0, dtype=np.float64), .15)
    source = (proto-rate_mean) / scale
    _, basis = np.linalg.eigh(source.T @ source)
    basis = basis[:, -cfg.rank:]
    target_total = q.sum(-1).mean(1, dtype=np.float64)
    target_center = target_total.mean(0)
    x = (target_total[rows]-target_center) / scale
    design = np.column_stack((x, np.ones(len(x))))
    w, v, delta, h = original.ridge_loo(design, source[labels] @ basis, weights, cfg.ridge)
    _, _, rw = original.affine_loo(x, source[labels], weights, cfg.ridge)
    lookup = np.zeros(len(q), dtype=int)
    lookup[rows] = np.arange(1, len(rows)+1)
    deltas_in_source_space = delta @ basis.T

    def map_bank(bank):
        # Per-window centers use target spikes without anchor labels.
        raw = bank.transpose(0, 1, 3, 2).astype(np.float64)
        bins = raw.shape[2]
        z = (raw - raw.mean((0, 1), keepdims=True)) / scale
        mapped = (z @ w[:-1] + w[-1]/bins) @ basis.T
        leverage = np.einsum("nrbu,nu->nrb",z[rows],v[:,:-1]) + v[:,-1,None,None]/bins
        mapped[rows] -= leverage[...,None] * deltas_in_source_space[:,None,None,:]
        mapped = mapped * rw[lookup,None,None,:] * scale + rate_mean/bins
        return np.maximum(mapped, 0.).astype(np.float32).transpose(0,1,3,2)

    return map_bank(q), map_bank(y), float(h.max())


def mathematical_checks():
    rng = np.random.default_rng(1441)
    q = rng.uniform(0,1,(40,4,12,6)).astype("f")
    y = rng.uniform(0,1,(40,4,12,8)).astype("f")
    proto = rng.uniform(.3,2,(40,12)).astype("f")
    rows = np.arange(20)
    weights = np.ones(len(rows))
    cfg = original.Config(.5,.1,16,8,1.,.17)
    qa, ya, h = direct_banks(q,y,proto,rows,rows,weights,cfg)
    altered = rows.copy()
    altered[0] = 30
    qb, yb, _ = direct_banks(q,y,proto,rows,altered,weights,cfg)
    # Changing a single anchor's label cannot change its own mapped query.
    np.testing.assert_allclose(qa[0],qb[0],atol=1e-6,rtol=0)
    np.testing.assert_allclose(ya[0],yb[0],atol=1e-6,rtol=0)
    constant = np.ones_like(proto)
    qc, yc, _ = direct_banks(q,y,constant,rows,rows,weights,cfg)
    np.testing.assert_allclose(qc,np.full_like(qc,1./6),atol=1e-6,rtol=0)
    np.testing.assert_allclose(yc,np.full_like(yc,1./8),atol=1e-6,rtol=0)
    return dict(anchor_own_label_delta=max(float(np.max(np.abs(qa[0]-qb[0]))),float(np.max(np.abs(ya[0]-yb[0])))),
                zero_signal_is_constant=True, test_leverage=h, ridge=original.unit_ridge())


def loop(prep, p, cfg, rounds):
    fit, days, q, y, proto, kernel, hooks = prep
    keys = tuple(hashlib.sha256(a.tobytes()+b.tobytes()+c.tobytes()).digest() for a,b,c in zip(q,y,p))
    order = np.argsort(np.asarray(keys,dtype="S32"),kind="stable")
    inv = np.argsort(order)
    q,y,p = q[order],y[order],p[order]
    for _ in range(rounds):
        rows, labels, weights = original.anchors(p,cfg)
        qa,ya,leverage = direct_banks(q,y,proto,rows,labels,weights,cfg)
        L = build_locked_logits_s1(fit,days,qa.reshape(*qa.shape[:2],-1),ya,kernel,hooks)
        p = posterior(L,cfg.tau)
        yield L[inv],p[inv],dict(n_anchors=len(rows),precision=float((order[rows]==labels).mean()),leverage=leverage)


def write(report, start):
    report["wall_s"] = time.monotonic()-start
    p = OUT/"REPORT.json"
    tmp = p.with_suffix(".partial")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)


def run():
    assert original.ALLOW_KAGGLE_SUBMIT is False
    start = time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    split = original.load_fold_ids(0)
    ids, sources, held = split.seen, split.train_sessions, split.heldout_session
    assert sources == ["session1","session2","session3"] and held=="session4"
    assert len(ids) == len(np.unique(ids)) == 2408
    truth = np.arange(len(ids))
    U = np.load(original.PATHS.runs/"exp40_expected_utility/utility_f0.npy")
    with np.load(original.PATHS.runs/"exp43_matrix_completion/correction_f0.npz") as z:
        U43 = corrected_utility(U,dict(z))
    with np.load(original.PATHS.root/".cache_tmp/exp96_native/kernel_t2_f0.npz",allow_pickle=True) as z:
        kernel = dict(z)
    report = dict(
        ALLOW_KAGGLE_SUBMIT=False, outer_read=False, stage="inner", math=mathematical_checks(), inner_base={}, grid=[],
        protocol="Use original frozen T2_1 inner s3 initializer. Fit direct weighted ridge from anchors into a low-rank, source-only canonical response space, adding only a source mean and a learned intercept. No identity prior, fixed diagonal, raw bypass, or baseline logit fusion. Both arms use identical mapping, reliability, and decoder. Select by estimated OCF on inner s3 before reading s4. Shuffled p must pass both iterations on each mouse. Open s4 only if the selected standalone beats T2_1 for both mice.",
    )
    preps, initial = {}, {}
    for m in original.MICE:
        L = np.load(original.MASTER/f"t2_inner_f0_{m}_v2.npy")
        p = posterior(L,original.TAU_BASE)
        initial[m] = p
        report["inner_base"][m] = original.metrics(L,p,U,U43,truth)
        preps[m] = original.prepare(m,[original.load_only(m,s,ids)[:,:3] for s in sources[:2]],original.load_only(m,sources[2],ids),kernel)
    write(report,start)
    for cfg in CONFIGS:
        values = [{},{}]
        for m in original.MICE:
            for t,(L,p,diag) in enumerate(loop(preps[m],initial[m],cfg,2)):
                values[t][m] = {**original.metrics(L,p,U,U43,truth),**diag}
        for t,v in enumerate(values,1):
            d = {m:v[m]["utility_f0"]-report["inner_base"][m]["utility_f0"] for m in original.MICE}
            report["grid"].append(dict(config=asdict(cfg),iteration=t,mice=v,delta=d,mean_delta=float(np.mean(list(d.values())))))
        print("inner",cfg,[{m:round(v[m]["utility_f0"],3) for m in v} for v in values],flush=True)
        write(report,start)
    chosen = max(report["grid"], key=lambda row:row["mean_delta"])
    report["inner_locked"] = chosen
    cfg = original.Config(**chosen["config"])
    report["row_perm_max_abs"] = {}
    report["shuffled"] = {}
    for m in original.MICE:
        fit,days,q,y,*rest = preps[m]
        perm = np.random.default_rng(1441).permutation(len(ids))
        a = next(loop(preps[m],initial[m],cfg,1))[0]
        b = next(loop((fit,days,q[perm],y[perm],*rest),initial[m][perm],cfg,1))[0]
        np.testing.assert_allclose(a[perm],b,atol=1e-4,rtol=0)
        report["row_perm_max_abs"][m] = float(np.max(np.abs(a[perm]-b)))
        shuffled = initial[m][np.random.default_rng(1440+int(m[-1])).permutation(len(ids))]
        report["shuffled"][m] = traces = []
        for L,p,diag in loop(preps[m],shuffled,cfg,2):
            val = original.metrics(L,p,U,U43,truth)
            traces.append({**val,**diag,"pass":val["post_top1"] < NULL_TOP1 and val["utility_f0"] <= NULL_UTILITY})
        write(report,start)
    neg_pass = all(v["pass"] for traces in report["shuffled"].values() for v in traces)
    inner_win = min(chosen["delta"].values())>0
    report["gates"] = dict(shuffled_pass=neg_pass, inner_beats_T2_1=inner_win)
    report["stage"] = "STOP_INNER" if not (neg_pass and inner_win) else "OUTER"
    write(report,start)
    print("Locked",chosen["delta"],"gates",report["gates"],flush=True)
    if not (neg_pass and inner_win):
        return
    pix = (np.load(original.PATHS.official/"train/pictures.npz")["images"]>=128).astype("B")*255
    memo = ExactPairOCFMemo(original.MASTER/"memo_t2_f0_run2b.npz")
    memo.path = OUT/"outer_pairs.npz"
    report["outer_read"] = True
    report["outer"] = {}
    all_scores = []
    for m in original.MICE:
        with np.load(original.MASTER/f"t2_f0_{m}.npz") as z:
            Lbase = z["L_base"]
        pbase = posterior(Lbase,original.TAU_BASE)
        prep = original.prepare(m,[original.load_only(m,s,ids)[:,:3] for s in sources],original.load_only(m,held,ids),kernel)
        L,p,diag = list(loop(prep,pbase,cfg,chosen["iteration"]))[-1]
        a,b = [eval_ocf_closed_bank(ids[(x @ U.T).argmax(1)],ids,pix,memo,n_workers=4) for x in (pbase,p)]
        all_scores.append((a,b))
        report["outer"][m] = dict(base=original.metrics(Lbase,pbase,U,U43,truth),
                                  candidate=original.metrics(L,p,U,U43,truth),
                                  anchor_diagnostic=diag, exact_base=float(a.mean()),exact_candidate=float(b.mean()))
        write(report,start)
    a,b = np.asarray(all_scores).mean(0)
    report["outer_exact_paired"] = paired_sample_bootstrap_z(b,a,seed=1441)
    report["stage"] = "COMPLETE_OUTER"
    write(report,start)


if __name__ == "__main__":
    run()
