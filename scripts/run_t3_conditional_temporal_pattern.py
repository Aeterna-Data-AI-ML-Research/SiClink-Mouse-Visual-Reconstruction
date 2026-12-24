"""Task 3 conditional temporal likelihood with fixed per-unit spike totals."""
import time

import numpy as np
from scipy.special import softmax

from scripts import run_t3_stroke_map as t3
from scripts.run_exp166_t3_hungarian import fold_context, mouse_raw
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT

OUT=t3.RUNS/"t3_conditional_temporal_pattern"
WINDOWS=((3,7),(7,11),(11,16),(16,23))
CONCENTRATION=8.
ALPHA=.10
SEED=21203
N=2408
ARMS=("exp70","conditional_timing","shuffled")


def counts(raw):
    return np.stack([raw[...,a:b].sum(-1) for a,b in WINDOWS],axis=-1).astype(np.float32)


def probabilities(days):
    total=np.stack([v.sum(1) for v in days])
    timing=[]
    for j,same in enumerate(total):
        day_prior=same.sum(0)+1.
        day_prior/=day_prior.sum(-1,keepdims=True)
        other=total.sum(0)-same
        other=(other+2.*day_prior)/(other.sum(-1,keepdims=True)+2.)
        numerator=same+3.*other+5.*day_prior
        timing.append(numerator/numerator.sum(-1,keepdims=True))
    return timing


def likelihood(query,timing):
    """Dirichlet-multinomial log likelihood up to row-only constants.

    The Dirichlet concentration sums to 8 per unit for every candidate. Its
    normalization depends on the observed unit totals, which are conditioned on.
    """
    x=query.reshape(len(query),-1)
    alpha=(CONCENTRATION*timing.reshape(len(timing),-1)).astype(np.float32)
    out=np.zeros((len(x),len(alpha)),dtype=np.float32)
    for spike in range(int(x.max())):
        above=x>spike
        if above.any():
            out+=above.astype(np.float32)@np.log(alpha+spike).T
    out-=out.mean(1,keepdims=True)
    out/=np.maximum(out.std(1,keepdims=True),1e-5)
    assert np.isfinite(out).all()
    return out


def demo():
    from siclink.exp28_krr_assign.baseline import load_block
    from siclink.paths import load_paths
    root=load_paths().demo
    b=load_block(root/"train/mice1/session1.npz",134,[(i,i+1) for i in range(25)])
    trial=np.resize(b["X"],(10,4,134,25))
    data=counts(trial[:,:3])
    p=probabilities([data]*3)[0]
    q=counts(trial[:,3])
    score=likelihood(q,p)
    np.testing.assert_allclose(likelihood(q[::-1],p),score[::-1],atol=1e-5)
    assert not np.any(likelihood(np.zeros_like(q),p))


def evaluate(ctx,mouse,memo,checkpoint):
    if checkpoint.exists():
        with np.load(checkpoint) as z: return dict(z)
    f,ids=ctx["f"],ctx["ids"]
    raw,train=mouse_raw(ctx,mouse)
    assert len(raw)==3 and all(x.shape[:2]==(N,3) for x in train)
    ptem=probabilities([counts(x) for x in train])
    with np.load(t3.BASE_CACHE/f"revised_f{f}_{mouse}.npz") as z: frozen=z["revised"]
    with np.load(t3.EXP70/f"f{f}_{mouse}.npz") as z:
        reference={k:z[k] for k in ("truth","pred","score","new")}
    truth=np.tile(ids,3)
    np.testing.assert_array_equal(truth,reference["truth"])
    rng=np.random.default_rng(SEED+10*f+int(mouse[-1]))
    outs={}
    for x,p,templates in zip(raw,frozen,ptem):
        term=likelihood(counts(x[:,3]),templates)
        logp=np.log(np.maximum(p.astype(np.float64),1e-30))
        for name,post in (
            ("exp70",p),("conditional_timing",softmax(logp+ALPHA*term,axis=1)),
            ("shuffled",softmax(logp+ALPHA*term[:,rng.permutation(N)],axis=1)),
        ):
            pred=ids[(post @ ctx["utility"].T).argmax(1)]
            outs.setdefault(name,[]).append((pred,t3.hit100(post)))
    record={}
    for arm in ARMS:
        pred,hit=(np.concatenate(a) for a in zip(*outs[arm]))
        exact=eval_ocf_closed_bank(pred,truth,ctx["pix"],memo,n_workers=4)
        if arm=="exp70":
            np.testing.assert_array_equal(pred,reference["pred"])
            np.testing.assert_array_equal(hit,reference["new"])
            np.testing.assert_allclose(exact,reference["score"],rtol=0,atol=1e-4)
        assert exact.shape==(7224,)
        record.update({arm+"_score":exact,arm+"_hit":hit,arm+"_pred":pred})
    partial=checkpoint.with_suffix(".partial.npz")
    np.savez_compressed(partial,**record)
    partial.replace(checkpoint)
    return record


def summarize(rows,seed):
    def v(k): return np.concatenate([r[k] for r in rows])
    return {a:dict(rows=len(v(a+"_score")),
                   exact_ocf=t3.stats(v(a+"_score"),v("exp70_score"),N,seed),
                   recall100=t3.stats(100*v(a+"_hit"),100*v("exp70_hit"),N,seed),
                   changed=int((v(a+"_pred")!=v("exp70_pred")).sum())) for a in ARMS}


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    demo()
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    report=dict(
        ALLOW_KAGGLE_SUBMIT=False,folds={},alpha=ALPHA,seed=SEED,
        protocol="Learn per-glyph, per-unit conditional allocation of spikes over four exp69 windows. Template probabilities shrink toward other-day glyph profiles and the session-wide timing distribution. Dirichlet-multinomial has fixed concentration 8 per unit, so unit spike totals are conditioned on and cannot directly favor a glyph. Add .10 times standardized timing log likelihood to frozen exp70 log posteriors. Shuffled test permutes candidate template columns. Fit on repeats 1–3 and compare against frozen exp70 on repeat 4, both mice and full folds.",
    )
    path=OUT/"REPORT.json"
    for f in (0,1):
        ctx=fold_context(f)
        local=OUT/f"pairs_f{f}.npz"
        seed=t3.RUNS/f"t3_gallery_repeat_reliability/pairs_f{f}.npz"
        memo=ExactPairOCFMemo(local if local.exists() else seed)
        memo.path=local
        rows=[]
        report["folds"][str(f)]=fold={}
        for mouse in t3.MICE:
            r=evaluate(ctx,mouse,memo,OUT/f"f{f}_{mouse}.npz")
            rows.append(r)
            fold[mouse]=summarize([r],SEED+f)
            print(f,mouse,{k:v["exact_ocf"]["delta_mean"] for k,v in fold[mouse].items()},flush=True)
            t3.save_json(path,report)
        fold["pooled"]=summarize(rows,SEED+f)
        t3.save_json(path,report)
    report["promotion_gate_pass"]=all(
        v["pooled"]["conditional_timing"]["exact_ocf"]["delta_mean"]>=.30
        and v["pooled"]["conditional_timing"]["exact_ocf"]["z"]>=2.5
        and v["pooled"]["shuffled"]["exact_ocf"]["delta_mean"]<=0
        for v in report["folds"].values()
    )
    report["wall_s"]=time.monotonic()-start
    t3.save_json(path,report)


if __name__=="__main__":
    main()
