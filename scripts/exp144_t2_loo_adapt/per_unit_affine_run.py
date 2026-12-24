"""Same-row per-unit affine oracle for EXP144, entirely on inner session 3."""
import json
import time

import numpy as np

from scripts.exp144_t2_loo_adapt import true_labels_run as oracle
from scripts.exp32_expected_ocf import posterior
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

EXP, ZI = oracle.EXP, oracle.zi
OUT = ZI.OUT / "per_unit_affine"


def fit_affine(x, z, weights, ridge):
    # Each neuron has a two-variable ridge problem. Subtract the anchor's
    # contribution from all sufficient statistics to fit its exact LOO map.
    terms = np.stack((np.ones_like(x), x, z, x*x, x*z, z*z), axis=1)
    weighted = weights[:, None, None] * terms
    total = weighted.sum(0, dtype=np.float64)
    mass, sx, sy, sxx, sxy, syy = np.concatenate([total[None],total[None]-weighted], axis=0).transpose(1,0,2)
    det = (mass+ridge)*(sxx+ridge)-sx*sx
    slope = ((mass+ridge)*sxy-sx*sy)/det
    offset = ((sxx+ridge)*sy-sx*sxy)/det
    var_x = np.maximum(sxx-sx*sx/mass,0)
    var_y = np.maximum(syy-sy*sy/mass,0)
    cov = sxy-sx*sy/mass
    reliability = np.sqrt(.25 + .75*np.clip(cov/np.maximum(np.sqrt(var_x*var_y),1e-8),0,1))
    return slope, offset, reliability, (mass+ridge, sx, sxx+ridge, det)


def per_unit_map(q, y, proto, rows, labels, weights, cfg):
    assert cfg.damping == 1.
    center = proto.mean(0,dtype=np.float64)
    scale = np.maximum(proto.std(0,dtype=np.float64),.15)
    totals = q.sum(-1).mean(1,dtype=np.float64)
    x = (totals[rows]-totals.mean(0))/scale
    target = (proto[labels]-center)/scale
    slope, offset, reliability, (a,b,d,det) = fit_affine(x,target,weights,cfg.ridge)
    leverage = weights[:,None]*(d[0]-2*b[0]*x+a[0]*x*x)/det[0]
    assert leverage.max()<.99
    lookup = np.zeros(len(q),dtype=int)
    lookup[rows] = np.arange(1,len(rows)+1)

    def apply(bank):
        raw = bank.transpose(0,1,3,2).astype(np.float64)
        n_bins = raw.shape[2]
        centered = (raw-raw.mean((0,1),keepdims=True))/scale
        mapped = slope[lookup,None,None,:]*centered + offset[lookup,None,None,:]/n_bins
        mapped = mapped*reliability[lookup,None,None,:]*scale + center/n_bins
        return np.maximum(mapped,0.).astype(np.float32).transpose(0,1,3,2)

    return apply(q),apply(y),float(leverage.max())


def checks(cfg):
    rng=np.random.default_rng(1443)
    x,z=rng.normal(size=(2,32,8))
    w=rng.uniform(.1,1,32)
    slope,offset,_,_=fit_affine(x,z,w,cfg.ridge)
    errors=[]
    for row in (0,7,21):
        use=np.arange(len(x))!=row
        for unit in range(x.shape[1]):
            a=np.column_stack((np.ones(use.sum()),x[use,unit]))
            h=(a.T*w[use])@a + cfg.ridge*np.eye(2)
            beta=np.linalg.solve(h,a.T@(w[use]*z[use,unit]))
            got=[offset[row+1,unit],slope[row+1,unit]]
            np.testing.assert_allclose(got,beta,atol=1e-9,rtol=0)
            errors.append(max(np.abs(beta-got)))
    q=rng.uniform(0,2,(32,4,8,6)).astype(np.float32)
    y=rng.uniform(0,2,(32,4,8,8)).astype(np.float32)
    prototype=rng.uniform(1,3,(32,8))
    rows=np.arange(20)
    qa,ya,_=per_unit_map(q,y,prototype,rows,rows,w[:20],cfg)
    different=rows.copy()
    different[0]=31
    qb,yb,_=per_unit_map(q,y,prototype,rows,different,w[:20],cfg)
    np.testing.assert_allclose(qa[0],qb[0],atol=1e-6,rtol=0)
    np.testing.assert_allclose(ya[0],yb[0],atol=1e-6,rtol=0)
    qa,ya,_=per_unit_map(q,y,np.ones_like(prototype),rows,rows,w[:20],cfg)
    np.testing.assert_allclose(qa,1/6,atol=1e-6,rtol=0)
    np.testing.assert_allclose(ya,1/8,atol=1e-6,rtol=0)
    return dict(brute_force_max_error=float(max(errors)), own_label_deletion=True, zero_signal_returns_constant=True)


def save(report):
    p=OUT/"REPORT.json"
    tmp=p.with_suffix(".partial")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)


def run():
    assert EXP.ALLOW_KAGGLE_SUBMIT is False
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    lock=json.loads((ZI.OUT/"REPORT.json").read_text())["inner_locked"]
    cfg=EXP.Config(**lock["config"])
    assert lock["iteration"]==1
    split=EXP.load_fold_ids(0)
    a,b,s3=split.train_sessions
    assert (a,b,s3,split.heldout_session)==("session1","session2","session3","session4")
    ids=split.seen
    assert len(ids)==len(np.unique(ids))==2408
    U=np.load(EXP.PATHS.runs/"exp40_expected_utility/utility_f0.npy")
    images=np.load(EXP.PATHS.official/"train/pictures.npz")["images"]
    pix=(images>=128).astype("B")*255
    with np.load(EXP.PATHS.root/".cache_tmp/exp96_native/kernel_t2_f0.npz",allow_pickle=True) as z:
        kernel=dict(z)
    prior=json.loads((oracle.OUT/"REPORT.json").read_text())
    local=OUT/"pairs.npz"
    memo=ExactPairOCFMemo(local if local.exists() else oracle.OUT/"pairs.npz")
    memo.path=local
    config={k:v for k,v in lock["config"].items() if k!="rank"}
    report=dict(
        status="inner_only",outer_read=False,ALLOW_KAGGLE_SUBMIT=False,
        cfg=config, cross_unit_rank=0, math=checks(cfg), mice={},
        protocol="Same inner s3 rows, pseudo-label assignments and confidence weights as the low-rank oracle. One independently ridge-fitted gain and intercept per neuron. Both coefficients have zero ridge prior. Apply exactly the same transformation to count and temporal views; no fixed unit path or raw blend. Same regularization, reliability, decoder, and tau as the locked zero-identity arm. Frozen T2_1 baseline is replayed from inner v2. Only sessions 1–3 are read.",
    )
    vectors=[]
    for m in EXP.MICE:
        logits=np.load(EXP.MASTER/f"t2_inner_f0_{m}_v2.npy")
        p0=posterior(logits,EXP.TAU_BASE)
        prep=EXP.prepare(m,[EXP.load_only(m,s,ids)[:,:3] for s in (a,b)],EXP.load_only(m,s3,ids),kernel)
        post,rows,pseudo,stats=oracle.score_adapted(prep,p0,cfg,mapper=per_unit_map)
        post["base"]=p0
        mask=np.zeros(len(ids),dtype=bool)
        mask[rows]=True
        pred={k:ids[(p@U.T).argmax(1)] for k,p in post.items()}
        with np.load(oracle.OUT/f"{m}.npz") as z:
            np.testing.assert_array_equal(rows,z["anchor_rows"])
            np.testing.assert_array_equal(pseudo,z["pseudo_label"])
            np.testing.assert_array_equal(pred["base"],z["pred_base"])
            baseline=z["score_base"]
        print(m,"matched anchor rows and exact T2_1 predictions",flush=True)
        scores={k:eval_ocf_closed_bank(v,ids,pix,memo,n_workers=4) for k,v in pred.items()}
        np.testing.assert_array_equal(scores["base"],baseline)
        vectors.append(scores)
        data=dict(
            all=oracle.summary(scores,np.ones(len(ids),dtype=bool)),
            non_anchors=oracle.summary(scores,~mask), anchors_only=oracle.summary(scores,mask),
            n_anchors=len(rows), matched_prior_rows=True, leverage=stats,
            prior_low_rank_exact=prior["mice"][m]["all"]["exact_ocf"],
        )
        report["mice"][m]=data
        np.savez_compressed(OUT/f"{m}.npz",anchor_rows=rows,pseudo_label=pseudo,
                            **{f"score_{k}":v for k,v in scores.items()})
        save(report)
        print(m,"exact OCF",data["all"]["exact_ocf"],flush=True)
    pooled={k:np.stack([row[k] for row in vectors]).mean(0) for k in vectors[0]}
    report["pooled"]=oracle.summary(pooled,np.ones(len(ids),dtype=bool))
    report["pooled"]["rows"]=2*len(ids)
    report["status"]="complete"
    report["wall_s"]=time.monotonic()-start
    save(report)


if __name__=="__main__":
    run()
