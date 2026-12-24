"""Task 3 gallery reliability from source-repeat noise and between-day drift."""
import json
import time

import numpy as np
import torch

from scripts.exp69_contrastive_retrieval import Retriever, neural_features
from scripts.exp70_union_reranker import episodes, posterior, rescore
from scripts.run_exp166_t3_hungarian import fold_context, get_ranker, mouse_raw, shipped_seed
from scripts import run_t3_stroke_map as exp70_ref
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT

OUT=exp70_ref.RUNS/"t3_gallery_repeat_reliability"
NETS=exp70_ref.RUNS/"exp167_t3_seed_ensemble/cache"
SEED=21103
N=2408
ARMS=("exp70","mean_weight","feature_weight")
STRENGTH=.5


def galleries(normalized):
    """Posterior pooling from estimated same-day and other-day mean-square errors."""
    means=np.stack([x.mean(1) for x in normalized])
    n_rep=normalized[0].shape[1]
    noise=np.stack([x.var(1,ddof=1).mean(0) for x in normalized])/n_rep
    # Average raw between-day variance includes repeat-mean measurement noise.
    drift=np.maximum(means.var(0,ddof=1).mean(0)-noise.mean(0),0.)
    drift=.75*drift+.25*np.repeat(drift.reshape(-1,4).mean(1),4)
    m=len(normalized)-1
    shared=means.mean(0)
    candidates={}
    reports=[]
    for i,own in enumerate(means):
        others=(means.sum(0)-own)/m
        other_error=(1.+1./m)*drift + (noise.sum(0)-noise[i])/(m*m)
        weight=other_error/np.maximum(noise[i]+other_error,1e-8)
        baseline_weight=.5+.5/len(means)
        weight=np.clip((1-STRENGTH)*baseline_weight+STRENGTH*weight,.20,.95)
        uniform=weight.mean(dtype=np.float32)
        candidates[i]=dict(exp70=.5*own+.5*shared,
                           mean_weight=(uniform*own+(1-uniform)*others).astype(np.float32),
                           feature_weight=(weight*own+(1-weight)*others).astype(np.float32))
        reports.append(dict(mean=float(uniform),p10=float(np.quantile(weight,.1)),p90=float(np.quantile(weight,.9))))
    return candidates,reports


def hit100(p):
    return (np.argpartition(p,-100,axis=1)[:,-100:]==np.arange(N)[:,None]).any(1)


def smoke():
    from siclink.exp28_krr_assign.baseline import load_block
    from siclink.paths import load_paths
    root=load_paths().demo
    d=load_block(root/"train/mice1/session1.npz",134,[(i,i+1) for i in range(25)])
    x=np.resize(d["X"],(10,3,134,25))
    v=neural_features(x)
    variants,_=galleries([v,v,v])
    for day in variants.values():
        np.testing.assert_allclose(day["exp70"],day["feature_weight"],atol=1e-6,rtol=0)


def evaluate(ctx,mouse,memo,checkpoint):
    if checkpoint.exists():
        with np.load(checkpoint) as z:
            return {k:z[k] for k in z.files}
    f,ids=ctx["f"],ctx["ids"]
    raw,train=mouse_raw(ctx,mouse)
    assert len(raw)==3 and all(x.shape[:2]==(N,3) for x in train)
    features=[neural_features(x) for x in train]
    means=[x.mean((0,1)) for x in features]
    scales=[np.maximum(.12,x.std((0,1))) for x in features]
    norm=[(x-m)/s for x,m,s in zip(features,means,scales)]
    gallery,info=galleries(norm)
    model=get_ranker(ctx,mouse,train)
    seed=shipped_seed(f,mouse)
    payload=torch.load(NETS/f"net_f{f}_{mouse}_s{seed}.pt",map_location="cpu",weights_only=True)
    net=Retriever(payload["width"])
    net.load_state_dict(payload["state"])
    net.eval()
    rows={k:[] for k in ARMS}
    rec={k:[] for k in ARMS}
    raw_recall={k:[] for k in ARMS}
    with torch.no_grad():
        for day,(q,g,base) in enumerate(episodes(train,[x[:,3:4] for x in raw],ctx["kernel"])):
            # Preserve the native operation order for the exact shipped control.
            for arm in ARMS:
                gal=g if arm=="exp70" else torch.from_numpy(gallery[day][arm])
                other=posterior(net(q,gal,ctx["ink"]).numpy(),.36)
                # Freeze exp70's auxiliary raw neural cosine feature. Only change
                # the retriever posterior when testing the gallery hypothesis.
                revised,_=rescore(model,base,other,q.numpy(),g.numpy())
                rows[arm].append(ids[(revised @ ctx["utility"].T).argmax(1)])
                rec[arm].append(hit100(revised))
                raw_recall[arm].append(hit100(other))
    record=dict(weights_json=json.dumps(info),truth=np.tile(ids,3))
    with np.load(exp70_ref.EXP70/f"f{f}_{mouse}.npz") as z:
        np.testing.assert_array_equal(np.concatenate(rows["exp70"]),z["pred"])
        np.testing.assert_array_equal(np.concatenate(rec["exp70"]),z["new"])
        expected=z["score"]
    for arm in ARMS:
        pred=np.concatenate(rows[arm])
        exact=eval_ocf_closed_bank(pred,record["truth"],ctx["pix"],memo,n_workers=4)
        record[arm+"_pred"]=pred
        record[arm+"_exact"]=exact
        record[arm+"_hit"]=np.concatenate(rec[arm])
        record[arm+"_retriever_hit"]=np.concatenate(raw_recall[arm])
        assert len(exact)==7224
        if arm=="exp70":
            np.testing.assert_allclose(exact,expected,atol=1e-4,rtol=0)
    part=checkpoint.with_suffix(".partial.npz")
    np.savez_compressed(part,**record)
    part.replace(checkpoint)
    return record


def summary(rows,f):
    def a(k): return np.concatenate([x[k] for x in rows])
    result={}
    for arm in ARMS:
        result[arm]=dict(
            queries=len(a(arm+"_pred")),
            changes=int((a(arm+"_pred")!=a("exp70_pred")).sum()),
            exact_ocf=exp70_ref.stats(a(arm+"_exact"),a("exp70_exact"),N,SEED+f),
            stack_recall100_pct=exp70_ref.stats(100*a(arm+"_hit"),100*a("exp70_hit"),N,SEED+f),
            retriever_recall100_pct=exp70_ref.stats(100*a(arm+"_retriever_hit"),100*a("exp70_retriever_hit"),N,SEED+f),
        )
    return result


def main():
    assert not ALLOW_KAGGLE_SUBMIT
    torch.set_num_threads(4)
    smoke()
    OUT.mkdir(exist_ok=True,parents=True)
    path=OUT/"REPORT.json"
    start=time.monotonic()
    report=dict(
        ALLOW_KAGGLE_SUBMIT=False,folds={},seed=SEED,
        protocol="Pool exp69 neural gallery templates using source-only, per-feature within-day repeat noise and excess between-day drift. Shrink each reliability weight halfway to the locked 2/3 matched-session coefficient. Compare fixed exp70, the same mean learned coefficient applied to every feature, and the feature-wise coefficient. Keep retriever weights, primary likelihood, exp70 logistic coefficients and auxiliary cosine, and MBR utility fixed. Full repeat-4 f0/f1, official PNG OCF. All settings frozen before outer reads.",
    )
    for f in (0,1):
        ctx=fold_context(f)
        local=OUT/f"pairs_f{f}.npz"
        memo=ExactPairOCFMemo(local if local.exists() else exp70_ref.RUNS/f"t3_stroke_union_confidence_gate/pairs_f{f}.npz")
        memo.path=local
        rows=[]
        report["folds"][str(f)]=fold={}
        for mouse in exp70_ref.MICE:
            record=evaluate(ctx,mouse,memo,OUT/f"f{f}_{mouse}.npz")
            rows.append(record)
            fold[mouse]=dict(weights=json.loads(str(record["weights_json"])),arms=summary([record],f))
            print(f,mouse,{k:v["exact_ocf"]["delta_mean"] for k,v in fold[mouse]["arms"].items()},flush=True)
            exp70_ref.save_json(path,report)
        fold["pooled"]=summary(rows,f)
        exp70_ref.save_json(path,report)
    report["promotion_gate_pass"]=all(
        f["pooled"]["feature_weight"]["exact_ocf"]["delta_mean"]>=.30
        and f["pooled"]["feature_weight"]["exact_ocf"]["z"]>=2.5
        for f in report["folds"].values()
    )
    report["wall_s"]=time.monotonic()-start
    exp70_ref.save_json(path,report)


if __name__=="__main__":
    main()
