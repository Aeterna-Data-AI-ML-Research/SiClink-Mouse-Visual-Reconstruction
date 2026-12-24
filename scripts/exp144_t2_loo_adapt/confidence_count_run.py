"""Gate the existing Task 2 count blend using label-free confidence and anchor support."""
import json
import time
from itertools import product

import numpy as np

from scripts.exp144_t2_loo_adapt import count_blend_run as blend
from scripts.exp32_expected_ocf import posterior
from siclink.exp95a_core.locked import gain_ll
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

EXP, ZI = blend.EXP, blend.ZI
OUT = ZI.OUT / "mice2_confidence_gated_count"
MOUSE = "mice2"
UNCERTAIN_QUANTILES = (.25, .50)
RELIABILITY_QUANTILES = (.50, .75)
BLENDS = (.05, .10, .20)
NEIGHBORS = 24


def anchor_support(mouse, source, target, kernel, anchors, labels, init):
    fit, _, q, _, _, _, _ = EXP.prepare(mouse,source,target,kernel)
    # Evaluate each assigned label against source-day rates on both target halves.
    # This does not fit anything to the pseudo-labels or use session 3 truth.
    rates = np.mean([x.mean(1) for x in fit],axis=0)
    counts = q.reshape(len(q),q.shape[1],-1)
    fraction = []
    for block in (counts[anchors,:2], counts[anchors,2:]):
        ll = gain_ll(block.sum(1),rates,np.ones(rates.shape[1]))
        rank = (ll > ll[np.arange(len(labels)),labels,None]).sum(1)
        fraction.append(1-rank/(len(rates)-1))
    consistency = np.minimum(*fraction)
    quality = np.sqrt(init[anchors, labels])*consistency

    # Estimate local trust from nearby anchors in stabilized response space.
    train = np.concatenate(fit,axis=1)
    stabil = 2*np.sqrt(train+.375)
    mu = stabil.mean((0,1))
    std = np.maximum(.12,stabil.std((0,1)))
    x = ((2*np.sqrt(counts+.375)).mean(1)-mu)/std
    x /= np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
    similarity = x @ x[anchors].T
    similarity[anchors,np.arange(len(anchors))] = -np.inf
    near = np.argpartition(similarity,-NEIGHBORS,axis=1)[:,-NEIGHBORS:]
    support = quality[near].mean(1)
    return support, quality, consistency


def evaluate_gate(scores, predictions, confidence, reliability, halves, use_reliability):
    candidates = [(0.,0.,0.)]
    candidates.extend(product(BLENDS,UNCERTAIN_QUANTILES,RELIABILITY_QUANTILES if use_reliability else (0.,)))
    chosen_score = np.empty(len(halves),dtype=np.float32)
    chosen_pred = np.empty(len(halves),dtype=np.int64)
    routed = np.zeros(len(halves),dtype=bool)
    settings = []
    for held in (0,1):
        train,test = halves!=held,halves==held
        observations=[]
        for weight, uq, rq in candidates:
            upper = float(np.quantile(confidence[train],uq))
            lower = float(np.quantile(reliability[train],rq)) if use_reliability else None
            keep = confidence <= upper
            if lower is not None:
                keep &= reliability >= lower
            if weight==0:
                keep[:] = False
            delta = np.where(keep,scores[weight]-scores[0.],0.)
            observations.append((float(delta[train].mean(dtype=np.float64)),keep,upper,lower))
        i = int(np.argmax([v[0] for v in observations]))
        gain,keep,upper,lower = observations[i]
        w,uq,rq = candidates[i]
        chosen_score[test]=np.where(keep[test],scores[w][test],scores[0.][test])
        chosen_pred[test]=np.where(keep[test],predictions[w][test],predictions[0.][test])
        routed[test]=keep[test]
        settings.append(dict(weight=w,held_half=held,uncertainty_quantile=uq,support_quantile=rq,
                             max_p_cutoff=upper,min_support_cutoff=lower,tune_delta=gain,
                             routed_rows=int(keep[test].sum()),
                             heldout_delta=float((chosen_score[test]-scores[0.][test]).mean(dtype=np.float64))))
    result=blend.describe(chosen_score,scores[0.])
    result.update(settings=settings,n_routed=int(routed.sum()),
                  changed=int((chosen_pred!=predictions[0.]).sum()))
    return result,chosen_pred,chosen_score,routed


def main():
    assert EXP.ALLOW_KAGGLE_SUBMIT is False
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    cfg=EXP.Config(**json.loads((ZI.OUT/"REPORT.json").read_text())["inner_locked"]["config"])
    split=EXP.load_fold_ids(0)
    a,b,s3=split.train_sessions
    assert (a,b,s3,split.heldout_session)==("session1","session2","session3","session4")
    ids=split.seen
    assert len(ids)==len(np.unique(ids))==2408
    U=np.load(EXP.PATHS.runs/"exp40_expected_utility/utility_f0.npy")
    pix=(np.load(EXP.PATHS.official/"train/pictures.npz")["images"]>=128).astype("B")*255
    with np.load(EXP.PATHS.root/".cache_tmp/exp96_native/kernel_t2_f0.npz",allow_pickle=True) as data:
        kernel=dict(data)
    beta=json.loads((EXP.PATHS.runs/"exp95_s1_core/REPORT_exp95_s1.json").read_text())["beta_star"][MOUSE]
    source=[EXP.load_only(MOUSE,s,ids)[:,:3] for s in (a,b)]
    target=EXP.load_only(MOUSE,s3,ids)
    archived=np.load(EXP.MASTER/f"t2_inner_f0_{MOUSE}_v2.npy")
    p=posterior(archived,EXP.TAU_BASE)
    view,adapted,timing,anchors,labels=blend.branch_scores(MOUSE,source,target,kernel,cfg,float(beta),archived)
    with np.load(blend.OUT/f"{MOUSE}.npz") as data:
        np.testing.assert_array_equal(anchors,data["anchor_rows"])
        warm_scores=dict(zip(blend.WEIGHTS,data["scores"]))
    with np.load(blend.views.ORACLE.OUT/f"{MOUSE}.npz") as data:
        np.testing.assert_array_equal(labels,data["pseudo_label"])
        exact_baseline=data["score_base"]
    reliability,anchor_quality,half_support=anchor_support(MOUSE,source,target,kernel,anchors,labels,p)
    confidence=p.max(1)
    preds,scores={},{}
    memo=ExactPairOCFMemo(blend.OUT/"pairs.npz")
    memo.path=OUT/"pairs.npz"
    for w in (0.,*BLENDS):
        L=((1-w)*view+w*adapted+timing).astype(np.float32)
        preds[w]=ids[(posterior(L,EXP.TAU_BASE)@U.T).argmax(1)]
        scores[w]=eval_ocf_closed_bank(preds[w],ids,pix,memo,n_workers=4)
        np.testing.assert_array_equal(scores[w],warm_scores[w])
    np.testing.assert_array_equal(scores[0.],exact_baseline)
    halves=np.empty(len(ids),dtype=int)
    halves[np.random.default_rng(blend.SEED).permutation(len(ids))]=np.arange(len(ids))%2
    arms={}
    for name,trust,use_rel in (
        ("confidence_and_reliability",reliability,True),
        ("confidence_only",reliability,False),
        ("shuffled_reliability",reliability[np.random.default_rng(1446).permutation(len(ids))],True),
    ):
        result,chosen_pred,chosen_score,routed=evaluate_gate(scores,preds,confidence,trust,halves,use_rel)
        np.testing.assert_array_equal(chosen_pred[~routed],preds[0.][~routed])
        verified=eval_ocf_closed_bank(chosen_pred,ids,pix,memo,n_workers=4)
        np.testing.assert_array_equal(verified,chosen_score)
        arms[name]=result
        print(name,result,flush=True)
    high=anchor_quality>=np.quantile(anchor_quality,.75)
    report=dict(
        ALLOW_KAGGLE_SUBMIT=False,outer_read=False,status="complete",mouse=MOUSE,anchors=len(anchors),
        protocol="Same pseudo-anchor affine count candidate and original effective timing as the ungated run. Gate operates on the decoded image: choose the predecoded count blend only for eligible queries and the original T2_1 image for every other query. Cutoffs from one s3 glyph half are frozen on the other. Quantile grid, blend weights and abstain were prespecified. Nearby anchor quality combines earlier Sinkhorn confidence with the worse of the two repeat-half source-template ranks. Exclude any anchor's own quality from its neighborhood. No target labels are used to compute anchor support. Confidence-only and shuffled-reliability are diagnostics.",
        ungated={str(w):blend.describe(s,scores[0.]) for w,s in scores.items()},
        gate=arms,
        anchor_quality_diagnostic=dict(all_precision=float((anchors==labels).mean()),
                                       top_quality_quartile_precision=float((anchors[high]==labels[high]).mean()),
                                       top_quality_n=int(high.sum()),median_worst_half_rank_pct=float(100*np.median(half_support))),
        rows=len(ids),wall_s=time.monotonic()-start,
    )
    (OUT/"REPORT.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
