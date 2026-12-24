"""Tune small pseudo-anchor count blends on session 3 with frozen T2_1 timing."""
import hashlib
import json
import time

import numpy as np

from scripts.exp144_t2_loo_adapt import separate_views_run as views
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z

EXP, ZI = views.EXP, views.ZI
OUT = ZI.OUT / "affine_count_blend"
WEIGHTS = (0., .05, .10, .20, .35)
SEED = 1445


def branch_scores(mouse, source, target, kernel, cfg, beta, archived):
    view, timing, fit, _, _, hooks, unit_weights = views.archived_branches(source,target,kernel,beta)
    frozen_timing = .75*add_evidence(view,timing,None)
    frozen = (view+frozen_timing).astype(np.float32)
    np.testing.assert_array_equal(frozen,archived)
    p = posterior(archived,EXP.TAU_BASE)
    q,y,proto = EXP.prepare(mouse,source,target,kernel)[2:5]
    hashes = [hashlib.sha256(a.tobytes()+b.tobytes()+c.tobytes()).digest() for a,b,c in zip(q,y,p)]
    order = np.argsort(np.asarray(hashes,dtype="S32"),kind="stable")
    reverse = np.argsort(order)
    rows, labels, weights = EXP.anchors(p[order],cfg)
    qa, _, _ = views.affine.per_unit_map(q[order],y[order],proto,rows,labels,weights,cfg)
    qa = qa[reverse]*unit_weights
    adapted = views.count_score(fit,qa.reshape(*qa.shape[:2],-1),kernel,hooks)
    return view, adapted, frozen_timing, order[rows], labels


def save(report):
    path=OUT/"REPORT.json"
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def describe(v,b):
    return dict(base=float(b.mean(dtype=np.float64)),exact_ocf=float(v.mean(dtype=np.float64)),
                **paired_sample_bootstrap_z(v,b,seed=SEED))


def tune(v, halves):
    # Each glyph half chooses a single shared weight across both mice for the
    # opposite half. The same glyph split is used for both mice.
    reference = v[:,0]
    scored = np.empty_like(reference)
    settings = []
    for h in (0,1):
        learn, val = halves!=h, halves==h
        grid = v[:,:,learn].mean((0,2),dtype=np.float64)
        choice = int(np.argmax(grid))
        scored[:,val] = v[:,choice,val]
        settings.append(dict(held_half=h,fit_rows_per_mouse=int(learn.sum()),weight=WEIGHTS[choice],
                             fit_ocf=grid.tolist(),
                             heldout_delta=[float(x) for x in (scored[:,val]-reference[:,val]).mean(1,dtype=np.float64)]))
    return dict(settings=settings,per_mouse={m:describe(scored[i],reference[i]) for i,m in enumerate(EXP.MICE)},
                pooled=describe(scored.mean(0),reference.mean(0)))


def main():
    assert EXP.ALLOW_KAGGLE_SUBMIT is False
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    cfg=EXP.Config(**json.loads((ZI.OUT/"REPORT.json").read_text())["inner_locked"]["config"])
    split=EXP.load_fold_ids(0)
    s1,s2,s3=split.train_sessions
    assert (s1,s2,s3,split.heldout_session)==("session1","session2","session3","session4")
    ids=split.seen
    assert len(ids)==len(np.unique(ids))==2408
    U=np.load(EXP.PATHS.runs/"exp40_expected_utility/utility_f0.npy")
    pix=(np.load(EXP.PATHS.official/"train/pictures.npz")["images"]>=128).astype("B")*255
    with np.load(EXP.PATHS.root/".cache_tmp/exp96_native/kernel_t2_f0.npz",allow_pickle=True) as z:
        kernel=dict(z)
    betas=json.loads((EXP.PATHS.runs/"exp95_s1_core/REPORT_exp95_s1.json").read_text())["beta_star"]
    local=OUT/"pairs.npz"
    memo=ExactPairOCFMemo(local if local.exists() else views.OUT/"pairs.npz")
    memo.path=local
    report=dict(
        status="inner_only",outer_read=False,ALLOW_KAGGLE_SUBMIT=False,weights=WEIGHTS,seed=SEED,mice={},
        protocol="Count logits are the convex blend of frozen T2_1 and the same prior zero-identity pseudo-anchor count logits. The effective archived timing logits stay fixed. Same 482 anchors, confidence weights, source recipe, exp40 utility and T2_1 tau=.17. Only sessions 1–3 are used. Exact OCF shared-weight selection is cross-fitted over two disjoint glyph halves of s3. Per-mouse weight selection on the same splits is exploratory. This remains within-day selection, not a new session holdout.",
    )
    values = []
    for mouse in EXP.MICE:
        frozen=np.load(EXP.MASTER/f"t2_inner_f0_{mouse}_v2.npy")
        source=[EXP.load_only(mouse,s,ids)[:,:3] for s in (s1,s2)]
        target=EXP.load_only(mouse,s3,ids)
        v0,va,timing,anchors,pseudo=branch_scores(mouse,source,target,kernel,cfg,float(betas[mouse]),frozen)
        with np.load(views.ORACLE.OUT/f"{mouse}.npz") as z:
            np.testing.assert_array_equal(anchors,z["anchor_rows"])
            np.testing.assert_array_equal(pseudo,z["pseudo_label"])
            baseline_scores=z["score_base"]
            baseline_pred=z["pred_base"]
        packed=[]
        for alpha in WEIGHTS:
            logits=((1-alpha)*v0+alpha*va+timing).astype(np.float32)
            p=posterior(logits,EXP.TAU_BASE)
            pred=ids[(p@U.T).argmax(1)]
            exact=eval_ocf_closed_bank(pred,ids,pix,memo,n_workers=4)
            if alpha==0:
                np.testing.assert_array_equal(pred,baseline_pred)
                np.testing.assert_array_equal(exact,baseline_scores)
            print(mouse,alpha,"exact OCF",float(exact.mean(dtype=np.float64)),flush=True)
            packed.append(exact)
        scores=np.stack(packed)
        assert scores.shape==(len(WEIGHTS),2408)
        values.append(scores)
        np.savez_compressed(OUT/f"{mouse}.npz",scores=scores,anchor_rows=anchors)
        report["mice"][mouse]=dict(grid={str(a):describe(x,scores[0]) for a,x in zip(WEIGHTS,scores)},n_anchors=len(anchors))
        save(report)
    all_scores=np.stack(values)
    halves=np.empty(len(ids),dtype=int)
    halves[np.random.default_rng(SEED).permutation(len(ids))]=np.arange(len(ids))%2
    report["crossfit_shared"]=tune(all_scores,halves)
    individual={}
    for i,m in enumerate(EXP.MICE):
        cv=np.empty(len(ids),dtype=np.float64)
        choices=[]
        for h in (0,1):
            learn,test=halves!=h,halves==h
            ind=int(np.argmax(all_scores[i][:,learn].mean(1,dtype=np.float64)))
            cv[test]=all_scores[i,ind,test]
            choices.append(WEIGHTS[ind])
        individual[m]=dict(held_halves_weights=choices,**describe(cv,all_scores[i,0]))
    report["crossfit_per_mouse_exploratory"]=individual
    report["status"]="complete"
    report["wall_s"]=time.monotonic()-start
    save(report)


if __name__=="__main__":
    main()
