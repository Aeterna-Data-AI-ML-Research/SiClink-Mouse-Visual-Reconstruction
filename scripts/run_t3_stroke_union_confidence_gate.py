"""Learn an exact-OCF confidence gate for the existing Task 3 union reranker."""
import json
import time
from itertools import product

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import run_t3_stroke_union_reranker as union
from scripts.run_t3_stroke_union_reranker import N, inner, stroke
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT

OUT = stroke.RUNS / "t3_stroke_union_confidence_gate"
SEED = 21003
QUANTILES = (.25,.50)
THRESHOLDS = (2.,1.,.5,.25,0.)
ARMS = ("ungated","confidence_only","learned")


def features(ship, shape, revised, utility, old_pick, new_pick):
    r=np.arange(len(ship))
    mb_ship=ship @ utility.T
    mb_shape=shape @ utility.T
    mb_new=revised @ utility.T
    top=np.partition(ship,-2,axis=1)[:,-2:]
    old_log=np.log(np.maximum(ship,1e-30))
    old_score=mb_ship[r,old_pick]
    shape_old=mb_shape[r,old_pick]
    values = np.column_stack([
        ship.max(1), top[:,1]-top[:,0], -(ship*old_log).sum(1), old_score,
        old_score-mb_ship[r,new_pick], mb_new[r,new_pick]-mb_new[r,old_pick],
        mb_shape[r,new_pick]-shape_old, shape.max(1), np.sqrt(ship*shape).sum(1),
        np.log(np.maximum(ship[r,new_pick],1e-30)), np.log(np.maximum(shape[r,new_pick],1e-30)),
        utility[new_pick,old_pick],
    ]).astype(np.float32)
    assert np.isfinite(values).all()
    return values


def infer_block(ctx, ranker, ship, shape):
    index,valid,feat,base=union.candidates(ship,shape,ctx["utility"])
    revised=union.rerank(ranker,ship,index,valid,feat)
    pred=(revised @ ctx["utility"].T).argmax(1)
    return dict(
        X=features(ship,shape,revised,ctx["utility"],base,pred),
        base_pred=ctx["ids"][base],new_pred=ctx["ids"][pred],
        base_hit=stroke.hit100(ship), new_hit=stroke.hit100(revised),
        in_union=((index==np.arange(N)[:,None])&valid).any(1),
    )


def score_inner(ctx, mouse, train, maps, hold, folder, memo):
    cache=folder/f"gate_inner{hold+1}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return dict(z)
    source=union.OUT/f"f{ctx['f']}_{mouse}"
    rows=[]
    for i in range(3):
        if i==hold:
            continue
        with np.load(source/f"train_repeat{i+1}.npz") as z:
            rows.append((z["X"],z["y"]))
    x,y=(np.concatenate(v) for v in zip(*rows))
    ranker=union.fit_classifier(x,y)
    print(f"f{ctx['f']} {mouse} held inner repeat {hold+1}",flush=True)
    blocks=[infer_block(ctx,ranker,ship,shape) for ship,shape in union.training_inputs(ctx,mouse,train,maps,hold)]
    data={k:np.concatenate([r[k] for r in blocks]) for k in blocks[0]}
    truth=np.tile(ctx["ids"],3)
    change=data["new_pred"]!=data["base_pred"]
    delta=np.zeros(len(truth),dtype=np.float32)
    if change.any():
        picks=np.r_[data["base_pred"][change],data["new_pred"][change]]
        targets=np.tile(truth[change],2)
        old,new=np.split(eval_ocf_closed_bank(picks,targets,ctx["pix"],memo,n_workers=4),2)
        delta[change]=new-old
    data["delta"]=delta
    data["changed"]=change
    tmp=cache.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**data)
    tmp.replace(cache)
    print(f"f{ctx['f']} {mouse} inner {hold+1}: {int(change.sum())} changes, exact delta {delta.mean():+.4f}",flush=True)
    return data


def train_gate(rows):
    x=np.concatenate([r["X"] for r in rows])
    delta=np.concatenate([r["delta"] for r in rows])
    changed=np.concatenate([r["changed"] for r in rows])
    cutoff={q:float(np.quantile(x[:,0],q)) for q in QUANTILES}
    fit=changed & (x[:,0]<=cutoff[max(QUANTILES)])
    assert fit.sum()>=32
    model=make_pipeline(StandardScaler(),Ridge(alpha=100.))
    return model.fit(x[fit],delta[fit]),cutoff,int(fit.sum())


def calibrate(records):
    grid=[(None,None),*product(QUANTILES,THRESHOLDS)]
    evaluated={k:[] for k in grid}
    metrics=[]
    for i,record in enumerate(records):
        gate,cutoff,n=train_gate([a for j,a in enumerate(records) if j!=i])
        x=record["X"]
        pred=gate.predict(x)
        for q,threshold in grid:
            active=np.zeros(len(x),dtype=bool)
            if q is not None:
                active = record["changed"] & (x[:,0]<=cutoff[q]) & (pred>=threshold)
            evaluated[q,threshold].append(dict(n=int(active.sum()),delta=float(np.where(active,record["delta"],0).mean())))
        metrics.append(n)
    best=max(grid,key=lambda k:np.mean([r["delta"] for r in evaluated[k]]))
    gate,cutoff,n=train_gate(records)
    report = dict(
        inner_gate_rows=n, per_rotation_fit_rows=metrics, selected_quantile=best[0], selected_min_predicted_OCF_gain=best[1],
        max_p_cutoff=cutoff[best[0]] if best[0] is not None else None,
        grid=[dict(quantile=q,min_gain=t,repeat_metrics=vals) for (q,t),vals in evaluated.items()],
    )
    return gate,cutoff,best,report


def eval_outer(ctx,mouse,raw,train,maps,gate,caps,setting):
    f=ctx["f"]
    model,_=union.fit_ranker(ctx,mouse,train,maps,union.OUT/f"f{f}_{mouse}")
    _,query=stroke.spike_inputs(train,raw)
    paint=inner.load_stroke(stroke.OUT/f"model_f{f}_{mouse}.pt",query[0].shape[1])
    with np.load(stroke.BASE_CACHE/f"revised_f{f}_{mouse}.npz") as z:
        frozen=z["revised"]
    blocks=[infer_block(ctx,model,ship,stroke.stroke_posterior(paint,q,day,maps))
            for day,(ship,q) in enumerate(zip(frozen,query))]
    data={k:np.concatenate([r[k] for r in blocks]) for k in blocks[0]}
    q, min_gain=setting
    data["confidence_only"]=data["X"][:,0]<=caps[.50]
    data["learned"] = np.zeros(len(data["X"]),dtype=bool) if q is None else (
        data["X"][:,0]<=caps[q]) & (data["base_pred"]!=data["new_pred"]) & (gate.predict(data["X"])>=min_gain)
    data["ungated"]=np.ones(len(data["X"]),dtype=bool)
    with np.load(union.OUT/f"f{f}_{mouse}/outer.npz") as z:
        for a,b in (("base_pred","base_pred"),("new_pred","reranked_pred"),("base_hit","base_hit"),
                    ("new_hit","reranked_hit"),("in_union","oracle_union_hit")):
            np.testing.assert_array_equal(data[a],z[b])
        data["base_score"],data["new_score"]=z["base_ocf"],z["reranked_ocf"]
        data["truth"]=z["truth"]
    if q is not None:
        assert np.all(data["X"][data["learned"],0]<=caps[q])
    return data


def summary(records, seed):
    def join(k):
        return np.concatenate([r[k] for r in records])
    old_hit,new_hit,available=map(join,("base_hit","new_hit","in_union"))
    old,new=map(join,("base_score","new_score"))
    missed=~old_hit
    n=len(old)
    report=dict(rows=n,exp70_misses=int(missed.sum()),stroke_union_available=int((missed&available).sum()),arms={})
    for name in ARMS:
        use=join(name)
        hit=np.where(use,new_hit,old_hit)
        scores=np.where(use,new,old)
        recovered=int((missed & hit & available).sum())
        report["arms"][name]=dict(
            reranked_rows=int(use.sum()), changed_final_images=int((use & (join("base_pred")!=join("new_pred"))).sum()),
            recovered_from_union=recovered, recovered_outside_both=int((~available & hit).sum()),
            exp70_hits_displaced=int((old_hit & ~hit).sum()), outside_recovered_pct_of_misses=100*recovered/int(missed.sum()),
            exact_ocf_vs_exp70=stroke.stats(scores,old,N,seed),
            exact_ocf_vs_ungated=stroke.stats(scores,new,N,seed),
            recall100_pct_vs_exp70=stroke.stats(100*hit,100*old_hit,N,seed),
        )
    return report


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    union.demo()
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    report=dict(
        ALLOW_KAGGLE_SUBMIT=False,folds={},seed=SEED,
        protocol="Use the prior union candidate classifier and fixed 35% mass update. Fit it on two inner-repeat rotations and predict the third. Fit a ridge confidence gate to the exact PNG OCF difference between the reranked glyph and exp70 on changed images in the lower half of exp70 max posterior. Use rotating inner-repeat validation to select the low-confidence quantile, minimum predicted gain, or bypass. Refit the gate on all inner repeats, read outer repeat 4 once, and route a row to the union ranking only when its proposed PNG changes and both gate thresholds pass. Outer candidate choices and exact OCF vectors are verified against the prior exp70 and ungated reranker caches. A confidence-only diagnostic routes the lower half of exp70 max posterior without learning a gain cutoff.",
    )
    dest=OUT/"REPORT.json"
    for f in (0,1):
        ctx=stroke.fold_context(f)
        maps=stroke.components(ctx["pix"][ctx["ids"]]).astype(np.float32)
        local=OUT/f"pairs_f{f}.npz"
        memo=ExactPairOCFMemo(local if local.exists() else union.OUT/f"pairs_f{f}.npz")
        memo.path=local
        report["folds"][str(f)]=fold={}
        rows=[]
        for mouse in stroke.MICE:
            folder=OUT/f"f{f}_{mouse}"
            folder.mkdir(exist_ok=True)
            raw,train=stroke.mouse_raw(ctx,mouse)
            records=[score_inner(ctx,mouse,train,maps,h,folder,memo) for h in range(3)]
            gate,caps,setting,calibration=calibrate(records)
            print(f"f{f} {mouse} locked gate {setting}",flush=True)
            fold[mouse]={"calibration":calibration}
            stroke.save_json(dest,report)
            outer=folder/"outer.npz"
            if outer.exists():
                with np.load(outer) as z:
                    data=dict(z)
            else:
                data=eval_outer(ctx,mouse,raw,train,maps,gate,caps,setting)
                tmp=outer.with_suffix(".partial.npz")
                np.savez_compressed(tmp,**data)
                tmp.replace(outer)
            rows.append(data)
            fold[mouse]["heldout"]=summary([data],SEED+f)
            print(f"f{f} {mouse} outer learned",fold[mouse]["heldout"]["arms"]["learned"],flush=True)
            stroke.save_json(dest,report)
        fold["pooled"]=summary(rows,SEED+f)
        stroke.save_json(dest,report)
    report["promotion_gate_pass"]=all(
        f["pooled"]["arms"]["learned"]["exact_ocf_vs_exp70"]["delta_mean"]>=.30
        and f["pooled"]["arms"]["learned"]["exact_ocf_vs_exp70"]["z"]>=2.5
        for f in report["folds"].values()
    )
    report["wall_s"]=time.monotonic()-start
    stroke.save_json(dest,report)


if __name__=="__main__":
    main()
