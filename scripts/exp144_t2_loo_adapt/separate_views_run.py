"""Adapt one frozen T2_1 likelihood branch at a time on inner session 3."""
import hashlib
import json
import time

import numpy as np

from scripts.exp144_t2_loo_adapt import per_unit_affine_run as affine
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence
from scripts.exp50_temporal_filters import project, time_bank, time_components
from siclink.exp95_s1.hooks import S1Hooks, score_time_gamma, split_half_reliability, unit_w_dead
from siclink.exp95a_core.locked import corrected_counts, hooked_view, _within_cov
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z

EXP, ZI, ORACLE = affine.EXP, affine.ZI, affine.oracle
OUT = ZI.OUT / "affine_separate_views"
ARMS = ("count_pseudo", "count_true", "timing_pseudo", "timing_true")


def count_score(fit, query, kernel, hooks):
    q = corrected_counts(fit, query, "locked")
    tw = _within_cov(2*np.sqrt(q+.375)) if hooks.beta_target_within > 0 else None
    return hooked_view(fit,q,kernel,None,hooks,target_within=tw)[2]


def timing_score(days, filters, query, kernel, hooks):
    tw_p = _within_cov(project(query,filters)) if hooks.beta_target_within > 0 else None
    return score_time_gamma(days,filters,query,kernel,None,hooks,target_within_proj=tw_p)


def archived_branches(raw_source, raw_target, kernel, beta):
    # This is the original inner T2_1 feature recipe, including its unit weights.
    uw = unit_w_dead(split_half_reliability(raw_target),.25)
    w = uw[None,None,:,None]
    trained = [x*w for x in raw_source]
    profiles = [x.reshape(-1,*x.shape[-2:]).mean(0) for x in trained]
    fit, days = map(list,zip(*(time_bank(x,p) for x,p in zip(trained,profiles))))
    q,y = time_bank(raw_target*w,np.mean(profiles,axis=0))
    hooks = S1Hooks(beta_target_within=beta,gamma_krr=.96)
    filters = time_components(days,"t2")
    view = count_score(fit,q,kernel,hooks)
    timing = timing_score(days,filters,y,kernel,hooks)
    return view,timing,fit,days,filters,hooks,w


def predict_views(source, target, kernel, mouse, p0, cfg, beta, archived, U):
    view,timing,fit,days,filters,hooks,w = archived_branches(source,target,kernel,beta)
    baseline = add_evidence(view,timing,.75).astype(np.float32)
    rebuilt = (posterior(baseline,EXP.TAU_BASE)@U.T).argmax(1)
    old = (p0@U.T).argmax(1)
    np.testing.assert_array_equal(rebuilt,old)
    # Preserve the *effective* original timing logits when changing the count
    # view. Re-running std matching with the new count score would rescale it.
    frozen_timing = .75*add_evidence(view,timing,None)
    unweighted = EXP.prepare(mouse,source,target,kernel)
    q,y,proto = unweighted[2:5]
    fingerprints = [hashlib.sha256(a.tobytes()+b.tobytes()+c.tobytes()).digest() for a,b,c in zip(q,y,p0)]
    order = np.argsort(np.asarray(fingerprints,dtype="S32"),kind="stable")
    reverse = np.argsort(order)
    rows,pseudo,weights = EXP.anchors(p0[order],cfg)
    true = order[rows]
    out = {"base":old}
    for label, ids in (("pseudo",pseudo),("true",true)):
        qa,ya,_ = affine.per_unit_map(q[order],y[order],proto,rows,ids,weights,cfg)
        # Bring the prior affine map's features into the frozen branch's units.
        qa = qa[reverse]*w
        ya = ya[reverse]*w
        new_view = count_score(fit,qa.reshape(*qa.shape[:2],-1),kernel,hooks)
        new_timing = timing_score(days,filters,ya,kernel,hooks)
        logits = {
            "count_"+label: new_view+frozen_timing,
            "timing_"+label: add_evidence(view,new_timing,.75),
        }
        for name, value in logits.items():
            out[name] = (posterior(value.astype(np.float32),EXP.TAU_BASE)@U.T).argmax(1)
    return out, true, pseudo, float(np.max(np.abs(baseline-archived)))


def stats(scores, mask):
    result = dict(rows=int(mask.sum()), base=float(scores["base"][mask].mean(dtype=np.float64)), arms={})
    for arm in ARMS:
        c,b = scores[arm][mask],scores["base"][mask]
        result["arms"][arm] = dict(exact_ocf=float(c.mean(dtype=np.float64)), **paired_sample_bootstrap_z(c,b,seed=1444))
    return result


def save(report):
    path=OUT/"REPORT.json"
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def main():
    assert EXP.ALLOW_KAGGLE_SUBMIT is False
    start=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    lock=json.loads((ZI.OUT/"REPORT.json").read_text())["inner_locked"]
    cfg=EXP.Config(**lock["config"])
    assert lock["iteration"]==1
    split=EXP.load_fold_ids(0)
    s1,s2,s3=split.train_sessions
    assert (s1,s2,s3,split.heldout_session)==("session1","session2","session3","session4")
    ids=split.seen
    assert len(ids)==len(np.unique(ids))==2408
    U=np.load(EXP.PATHS.runs/"exp40_expected_utility/utility_f0.npy")
    pix=(np.load(EXP.PATHS.official/"train/pictures.npz")["images"]>=128).astype("B")*255
    weights=json.loads((EXP.PATHS.runs/"exp95_s1_core/REPORT_exp95_s1.json").read_text())["beta_star"]
    with np.load(EXP.PATHS.root/".cache_tmp/exp96_native/kernel_t2_f0.npz",allow_pickle=True) as z:
        kernel=dict(z)
    local=OUT/"pairs.npz"
    memo=ExactPairOCFMemo(local if local.exists() else affine.OUT/"pairs.npz")
    memo.path=local
    report=dict(
        ALLOW_KAGGLE_SUBMIT=False, status="inner_only", outer_read=False, mice={}, tau=EXP.TAU_BASE,
        protocol="All arms use the same 482 rows and confidence weights from the zero-identity run. Real and oracle versions reuse the per-unit count/temporal map, preserving the archived T2_1 source weights and branch models. Count-only changes the count-derived view and freezes the original row-matched timing contribution. Timing-only freezes the count-derived view and rebuilds the GEVP score and its native scaling. All arms use T2_1 tau=.17 and exp40 utility. No sessions beyond s3 are read.",
    )
    vectors=[]
    for mouse in EXP.MICE:
        archived=np.load(EXP.MASTER/f"t2_inner_f0_{mouse}_v2.npy")
        p0=posterior(archived,EXP.TAU_BASE)
        source=[EXP.load_only(mouse,s,ids)[:,:3] for s in (s1,s2)]
        target=EXP.load_only(mouse,s3,ids)
        pred,anchors,pseudo,parity=predict_views(source,target,kernel,mouse,p0,cfg,float(weights[mouse]),archived,U)
        with np.load(ORACLE.OUT/f"{mouse}.npz") as z:
            np.testing.assert_array_equal(anchors,z["anchor_rows"])
            np.testing.assert_array_equal(pseudo,z["pseudo_label"])
            np.testing.assert_array_equal(ids[pred["base"]],z["pred_base"])
            expected=z["score_base"]
        print(mouse,"frozen prediction and anchor parity",flush=True)
        scores={k:eval_ocf_closed_bank(ids[v],ids,pix,memo,n_workers=4) for k,v in pred.items()}
        np.testing.assert_array_equal(scores["base"],expected)
        vectors.append(scores)
        non_anchor=np.ones(len(ids),dtype=bool)
        non_anchor[anchors]=False
        report["mice"][mouse]=dict(
            baseline_logit_max_abs=parity,anchor_n=len(anchors),
            all=stats(scores,np.ones(len(ids),dtype=bool)),non_anchor=stats(scores,non_anchor),
        )
        np.savez_compressed(OUT/f"{mouse}.npz",anchor_rows=anchors,**{f"score_{k}":v for k,v in scores.items()})
        print(mouse,{k:float(v.mean()) for k,v in scores.items()},flush=True)
        save(report)
    pooled={k:np.stack([v[k] for v in vectors]).mean(0) for k in vectors[0]}
    report["pooled"]=stats(pooled,np.ones(len(ids),dtype=bool))
    report["pooled"]["rows"]=len(ids)*len(vectors)
    report["status"]="complete"
    report["wall_s"]=time.monotonic()-start
    save(report)


if __name__=="__main__":
    main()
