"""Nested Task 3 reranking on the union of exp70 and stroke-map top 100 lists."""
import json
import time

import numpy as np
import torch
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts import run_t3_stroke_promotion_gate as inner
from scripts import run_t3_stroke_map as stroke
from scripts.exp70_union_reranker import episodes, posterior
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT

OUT = stroke.RUNS / "t3_stroke_union_reranker"
SEED = 20903
SIZE = 100
REPLACE = .35
NEGATIVE_KEEP = .08
N = 2408


def sorted_top(p):
    ix = np.argpartition(p, -SIZE, axis=1)[:, -SIZE:]
    values = np.take_along_axis(p,ix,axis=1)
    return np.take_along_axis(ix,np.argsort(-values,axis=1,kind="stable"),axis=1)


def candidates(ship, contour, utility):
    n = len(ship)
    rows = np.arange(n)[:,None]
    old, shape = sorted_top(ship), sorted_top(contour)
    ids = np.concatenate([old, shape],axis=1)
    erank = np.full(ship.shape, SIZE, dtype=np.int16)
    srank = np.full(ship.shape, SIZE, dtype=np.int16)
    erank[rows,old] = np.arange(SIZE)
    srank[rows,shape] = np.arange(SIZE)
    er,sr=erank[rows,ids],srank[rows,ids]
    valid = np.ones(ids.shape,dtype=bool)
    valid[:,SIZE:] = er[:,SIZE:] == SIZE
    log_ship=np.log(np.maximum(ship[rows,ids],1e-30))
    log_shape=np.log(np.maximum(contour[rows,ids],1e-30))
    mb = ship @ utility.T
    top_pick = mb.argmax(1)
    expected = mb[rows,ids]
    best = mb.max(1,keepdims=True)
    overlap = np.sqrt(ship*contour).sum(1,keepdims=True)
    covariates = np.broadcast_arrays(
        log_ship,log_shape,log_shape-log_ship,np.log1p(er),np.log1p(sr),expected,best-expected,
        er==SIZE,sr==SIZE,ship.max(1,keepdims=True),contour.max(1,keepdims=True),overlap,
        utility[ids,top_pick[:,None]],
    )
    features = np.stack(covariates,axis=-1).astype(np.float32)
    assert np.isfinite(features).all()
    return ids,valid,features,top_pick


def rerank(model, ship, ids, valid, features):
    logits = np.full(valid.shape, -np.inf)
    logits[valid] = model.decision_function(features[valid])
    rows,cols=np.nonzero(valid)
    selected=ids[rows,cols]
    original=ship[rows,selected]
    union_mass=np.bincount(rows,weights=original,minlength=len(ship))
    out=ship.copy()
    out[rows,selected] = (1-REPLACE)*original + REPLACE*softmax(logits,axis=1)[valid]*union_mass[rows]
    np.testing.assert_allclose(out.sum(1),ship.sum(1),atol=1e-6,rtol=0)
    return out


def demo():
    stroke.demo_smoke()
    rng=np.random.default_rng(SEED)
    p=softmax(rng.normal(size=(120,120)),axis=1).astype(np.float32)
    q=softmax(rng.normal(size=(120,120)),axis=1).astype(np.float32)
    ix,valid,x,_=candidates(p,q,np.eye(120,dtype=np.float32))
    assert all(len(set(r[m]))==int(m.sum()) for r,m in zip(ix,valid))
    class Uniform:
        def decision_function(self,x):
            return np.zeros(len(x))
    rerank(Uniform(),p,ix,valid,x)


def training_inputs(ctx, mouse, train, maps, hold):
    f=ctx["f"]
    source=[np.delete(day,hold,axis=1) for day in train]
    net=inner.fitted_retriever(source,ctx["ink"],f,mouse,hold)
    query=[]
    fit_features=[]
    for day in train:
        features=stroke.neural_features(day).astype(np.float32)
        fit=np.delete(features,hold,axis=1)
        mean=fit.mean((0,1))
        scale=np.maximum(fit.std((0,1)),.12)
        query.append((features[:,hold]-mean)/scale)
        fit_features.append((fit-mean)/scale)
    path=inner.SPATIAL/f"f{f}_{mouse}"/f"inner_repeat{hold+1}.pt"
    if path.exists():
        paint=inner.load_stroke(path,query[0].shape[1])
    else:
        save=OUT/f"f{f}_{mouse}"/f"paint_inner{hold+1}.pt"
        paint,_=stroke.fit(fit_features,maps,SEED+100*f+10*int(mouse[-1])+hold,stroke.EPOCHS,save)
    blocks=[]
    with torch.no_grad():
        for day,(q,g,base) in enumerate(episodes(source,[x[:,hold:hold+1] for x in train],ctx["kernel"])):
            other=posterior(net(q,g,ctx["ink"]).numpy(),.36)
            stroke_p=stroke.stroke_posterior(paint,query[day],day,maps)
            blocks.append((q.numpy(),g.numpy(),base,other,stroke_p))
    return inner.nested_posteriors(blocks,SEED+100*f+hold)


def fit_ranker(ctx,mouse,train,maps,folder):
    features, labels, train_counts = [], [], []
    for hold in range(3):
        cache=folder/f"train_repeat{hold+1}.npz"
        if cache.exists():
            with np.load(cache) as d:
                x,y=d["X"],d["y"]
        else:
            print(f"f{ctx['f']} {mouse} preparing inner repeat {hold+1}",flush=True)
            rng=np.random.default_rng(SEED+100*ctx["f"]+10*int(mouse[-1])+hold)
            packed=[]
            for ship, shape in training_inputs(ctx,mouse,train,maps,hold):
                ids,valid,feat,_=candidates(ship,shape,ctx["utility"])
                match=ids==np.arange(N)[:,None]
                keep=valid & (match | (rng.random(match.shape)<NEGATIVE_KEEP))
                packed.append((feat[keep],match[keep]))
            assert len(packed)==3
            x,y=(np.concatenate(t) for t in zip(*packed))
            tmp=cache.with_suffix(".partial.npz")
            np.savez_compressed(tmp,X=x,y=y)
            tmp.replace(cache)
        train_counts.append(dict(sampled_candidates=len(y),positives=int(y.sum())))
        features.append(x)
        labels.append(y)
    return fit_classifier(np.concatenate(features),np.concatenate(labels)),train_counts


def fit_classifier(x, y):
    model=HistGradientBoostingClassifier(
        max_iter=70, max_leaf_nodes=15, learning_rate=.08, min_samples_leaf=120,
        l2_regularization=4, early_stopping=False, random_state=SEED,
    )
    return model.fit(x,y)


def evaluate_outer(ctx,mouse,raw,train,maps,model,memo):
    f, ids = ctx["f"],ctx["ids"]
    _,query=stroke.spike_inputs(train,raw)
    paint=inner.load_stroke(stroke.OUT/f"model_f{f}_{mouse}.pt",query[0].shape[1])
    with np.load(stroke.BASE_CACHE/f"revised_f{f}_{mouse}.npz") as data:
        frozen=data["revised"]
    with np.load(stroke.EXP70/f"f{f}_{mouse}.npz") as data:
        old={k:data[k] for k in ("truth","pred","score","new")}
    assert frozen.shape==(3,N,N)
    np.testing.assert_array_equal(old["truth"],np.tile(ids,3))
    logs=[]
    for s,(ship,x) in enumerate(zip(frozen,query)):
        shape=stroke.stroke_posterior(paint,x,s,maps)
        idx,valid,features,baseline=candidates(ship,shape,ctx["utility"])
        revised=rerank(model,ship,idx,valid,features)
        truth=np.arange(N)
        logs.append(dict(base_pred=ids[baseline],reranked_pred=ids[(revised@ctx["utility"].T).argmax(1)],
                         base_hit=stroke.hit100(ship),reranked_hit=stroke.hit100(revised),
                         oracle_union_hit=((idx==truth[:,None])&valid).any(1),union_size=valid.sum(1)))
    out={k:np.concatenate([row[k] for row in logs]) for k in logs[0]}
    np.testing.assert_array_equal(out["base_pred"],old["pred"])
    np.testing.assert_array_equal(out["base_hit"],old["new"])
    with np.load(stroke.OUT/f"f{f}_{mouse}.npz") as data:
        np.testing.assert_array_equal(out["oracle_union_hit"],data["old_hit"]|data["stroke_hit"])
    out["base_ocf"]=eval_ocf_closed_bank(out["base_pred"],old["truth"],ctx["pix"],memo,n_workers=4)
    np.testing.assert_allclose(out["base_ocf"],old["score"],atol=1e-4,rtol=0)
    out["reranked_ocf"]=eval_ocf_closed_bank(out["reranked_pred"],old["truth"],ctx["pix"],memo,n_workers=4)
    out["truth"]=old["truth"]
    assert len(out["reranked_ocf"])==7224
    return out


def summarize(rows, seed):
    def a(k):
        return np.concatenate([r[k] for r in rows])
    base,rank,union=a("base_hit"),a("reranked_hit"),a("oracle_union_hit")
    gained = int((~base & rank & union).sum())
    gained_outside_union = int((~union & rank).sum())
    lost = int((base & ~rank).sum())
    missed = int((~base).sum())
    outside=int((~base&union).sum())
    assert gained <= outside
    return dict(
        rows=len(base),outside_exp70_top100=missed,outside_in_union=outside,
        outside_recovered_by_reranker=gained,outside_both_lists_moved_into_top100=gained_outside_union,
        exp70_hits_lost_by_reranker=lost,
        outside_recovered_pct_of_misses=100*gained/missed,
        mean_union_size=float(a("union_size").mean()),
        recall100_pct=stroke.stats(100*rank,100*base,N,seed),
        exact_ocf=stroke.stats(a("reranked_ocf"),a("base_ocf"),N,seed),
    )


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    demo()
    OUT.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    report=dict(
        ALLOW_KAGGLE_SUBMIT=False,folds={},seed=SEED,reallocated_union_mass=REPLACE,
        protocol="Fit one gradient-boosted candidate classifier per mouse and fold on inner held-out repeats 1–3. Original exp70 inner ranker cross-fitted by glyph and both underlying retrievers fit on the two remaining repeats. Train with all true candidates and 8% uniform-sampled negatives. Use unique union of exp70 and uniform stroke-map top 100s. Redistribute a fixed 35% of probability mass within the union according to learned logits and retain exp70 probabilities outside. Test on untouched repeat 4 with frozen exp70/outer stroke model and shipped MBR utility. No outer retuning.",
    )
    dest=OUT/"REPORT.json"
    for f in (0,1):
        ctx=stroke.fold_context(f)
        maps=stroke.components(ctx["pix"][ctx["ids"]]).astype(np.float32)
        local=OUT/f"pairs_f{f}.npz"
        memo=ExactPairOCFMemo(local if local.exists() else stroke.OUT/f"pairs_f{f}.npz")
        memo.path=local
        rows=[]
        report["folds"][str(f)]=fold={}
        for mouse in stroke.MICE:
            folder=OUT/f"f{f}_{mouse}"
            folder.mkdir(exist_ok=True)
            raw, train = stroke.mouse_raw(ctx,mouse)
            result=folder/"outer.npz"
            if result.exists():
                with np.load(result) as data:
                    rows.append({k:data[k] for k in data.files if k!="train_counts"})
                    training=json.loads(str(data["train_counts"]))
            else:
                model,training=fit_ranker(ctx,mouse,train,maps,folder)
                scores=evaluate_outer(ctx,mouse,raw,train,maps,model,memo)
                tmp=result.with_suffix(".partial.npz")
                np.savez_compressed(tmp,train_counts=json.dumps(training),**scores)
                tmp.replace(result)
                rows.append(scores)
            fold[mouse]=dict(training=training,**summarize(rows[-1:],SEED+f))
            print(f"finished f{f} {mouse}",fold[mouse],flush=True)
            stroke.save_json(dest,report)
        fold["pooled"]=summarize(rows,SEED+f)
        stroke.save_json(dest,report)
    report["promotion_gate_pass"]=all(
        f["pooled"]["exact_ocf"]["delta_mean"]>=.30 and f["pooled"]["exact_ocf"]["z"]>=2.5
        for f in report["folds"].values()
    )
    report["wall_s"]=time.monotonic()-start
    stroke.save_json(dest,report)


if __name__=="__main__":
    main()
