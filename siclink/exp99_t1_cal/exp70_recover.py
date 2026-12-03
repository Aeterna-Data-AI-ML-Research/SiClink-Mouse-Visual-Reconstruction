"""Regenerate missing exp70 inputs and score nested permutation alternatives."""

import json
import os
import subprocess
import tarfile
from collections import defaultdict
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.exp69_contrastive_retrieval import (
    add_evidence, neural_features, posterior, score_time, time_bank,
    time_components, train_model, view,
)
from scripts.exp32_promoted import prepare_stimuli
from scripts.exp70_union_reranker import design, inner_net, ranker, rescore
from siclink.innovative1.arm_a import Scores, atomic_json
from siclink.innovative1.baselines import ClosedFold, MICE, RUNS, catalog_data, recording
from siclink.innovative1.permutation import bethe, fractional, gumbel_matching, scaled_logits, sinkhorn, support
from siclink.paired_gate import paired_sample_bootstrap_z


OUT = RUNS/"exp99_t1_cal"
CACHE = Path(".cache_tmp/exp99_t1_cal/exp70")
TEMP = .36
IDENTITY = ("base", 0, 0., 0.)
MODES = ("pre_rescore", "direct_pre_rescore", "post_rescore")
SCALE = (.85, 1., 1.15, 1.35)


class ArchivedFold(ClosedFold):
    @cached_property
    def kernel(self):
        images = catalog_data()[0]
        held = (images[self.split.unseen_targets] >= 128).astype("B") * 255
        return prepare_stimuli(self.pixels, held)[0]


def episode_logits(train, queries, kernel, leave_day=None):
    features = [neural_features(x) for x in train]
    means = [x.mean((0,1)) for x in features]
    scales = [np.maximum(.12,x.std((0,1))) for x in features]
    templates = [(x.mean(1)-m)/s for x,m,s in zip(features,means,scales)]
    shared = np.mean(templates,axis=0)
    profiles = [x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
    fit, days = zip(*(time_bank(x, p) for x,p in zip(train,profiles)))
    filters = time_components(days,"t3")
    for j, trial in enumerate(queries):
        session = j if leave_day is None else None
        profile = profiles[j] if leave_day is None else np.mean(profiles,axis=0)
        q,y = time_bank(trial,profile)
        base = add_evidence(view(fit,q,kernel,session)[2],score_time(days,filters,y,kernel,session),.35)
        m = means[j] if leave_day is None else np.mean(means,axis=0)
        s = scales[j] if leave_day is None else np.mean(scales,axis=0)
        obs = (neural_features(trial)[:,0]-m)/s
        gallery = .5*templates[j]+.5*shared if leave_day is None else shared
        yield torch.from_numpy(obs),torch.from_numpy(gallery),base


def nested_ranker(train, kernel, ink, net, seed):
    """Train the same nine-feature reranker on two repeats, leaving the calibration day out."""
    rng = np.random.default_rng(seed)
    features, labels = [], []
    for day, query in enumerate(train):
        gallery_days = [x for j,x in enumerate(train) if j != day]
        for repeat in range(2):
            q,g,l = next(episode_logits(gallery_days,[query[:,repeat:repeat+1]],kernel,leave_day=day))
            with torch.no_grad():
                other = posterior(net(q,g,ink).numpy(),TEMP)
            ix,valid,x = design(posterior(l,TEMP),other,q.numpy(),g.numpy())
            y = ix==np.arange(len(ix))[:,None]
            keep = valid & (y | (rng.random(y.shape)<.07))
            features.append(x[keep])
            labels.append(y[keep])
    return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=350)).fit(
        np.concatenate(features),np.concatenate(labels)
    )


def latest_memo(scorer, fold):
    index = {int(v):i for i,v in enumerate(fold.ids)}
    with np.load(RUNS/"exp70_union_reranker"/f"pairs_f{fold.fold}.npz", allow_pickle=False) as z:
        mask = np.array([int(a) in index and int(b) in index for a,b in zip(z["i"],z["j"])])
        ai = [index[int(a)] for a in z["i"][mask]]
        bi = [index[int(b)] for b in z["j"][mask]]
        scorer.cache[ai,bi] = z["v"][mask]


def save_block(path, arrays):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle,**arrays)
    tmp.replace(path)


def upload(f, phase, paths, report):
    link_file=Path(".cache_tmp/exp99_t1_cal/private_links")/f"fold{f}_{phase}"
    if not link_file.exists():
        return
    receipts=report.setdefault("matrix_archives",{})
    if f"fold{f}_{phase}" in receipts and receipts[f"fold{f}_{phase}"]["uploaded"]:
        return
    assert len(paths)==(6 if phase=="outer" else 18)
    tar=CACHE.parent/f"fold{f}_{phase}.tar"
    with tarfile.open(tar,"w") as archive:
        for source in paths:
            archive.add(source,arcname=source.name,recursive=False)
    config=f'url = "{link_file.read_text().strip()}"\n'
    try:
        response=subprocess.run(
            ["curl","--config","-","--silent","--fail","--retry","1","--max-time","150",
             "--upload-file",str(tar),"-H","x-amz-server-side-encryption: AES256"],
            input=config,text=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=170,
        )
        sent=response.returncode==0
    except subprocess.TimeoutExpired:
        sent=False
    receipts[f"fold{f}_{phase}"]={"uploaded":sent,"bytes":tar.stat().st_size,"blocks":len(paths),
        "object":f"siclink/innovative1/2026-12-03/exp70-recovery/fold{f}_{phase}.tar"}
    tar.unlink()
    print(f"Archive f{f} {phase} uploaded: {sent}",flush=True)


def recover(fold, inner):
    for mi,mouse in enumerate(MICE):
        train_days = fold.split.train_sessions
        raw = [recording(mouse,d)[fold.ids] for d in train_days]
        source = [x[:,:3] for x in raw]
        seed = 690+2*fold.fold+mi+1
        for h in (range(3) if inner else (3,)):
            paths = [CACHE/f"f{fold.fold}_{mouse}_rep{h}_day{d}.npz" for d in range(3)]
            if not all(path.exists() for path in paths):
                train = [np.delete(x,h,axis=1) for x in source] if inner else source
                if inner:
                    network = inner_net(train,fold.ink,seed+1000+h)
                    ranking = nested_ranker(train,fold.kernel,fold.ink,network,seed+2300+h)
                else:
                    ranking = ranker(train,fold.kernel,fold.ink,seed+1000)
                    network,_ = train_model(train,fold.kernel,fold.ink,seed)
                for j,(q,g,l) in enumerate(episode_logits(train,[x[:,h:h+1] for x in raw],fold.kernel)):
                    if paths[j].exists():
                        continue
                    with torch.no_grad():
                        other = network(q,g,fold.ink).numpy()
                    p = posterior(l,TEMP)
                    n = posterior(other,TEMP)
                    revised,blend = rescore(ranking,p,n,q.numpy(),g.numpy())
                    save_block(paths[j],{
                        "L_base":l.astype("f"),"L_other":other.astype("f"),"P_rescore":revised.astype("f"),
                        "P_blend":blend.astype("f"),"q":q.numpy(),"g":g.numpy(),
                        "feature_mean":ranking[0].mean_,"feature_scale":ranking[0].scale_,
                        "coef":ranking[1].coef_.ravel(),"intercept":ranking[1].intercept_,
                        "glyph_ids":fold.ids,"truth":fold.ids,"hold_repeat":np.array(h),
                        "session":np.array(train_days[j]),"mouse":np.array(mouse),
                    })
                    print(f"Recovered f{fold.fold} {mouse} repeat{h} {train_days[j]}",flush=True)
            for path in paths:
                yield path


def variants(logits, post, settings, seed):
    l=torch.as_tensor(logits,device="cuda",dtype=torch.float32)
    a=l.clamp_min(1e-30).log() if post else scaled_logits(l,TEMP)
    sk, graph, gumbel, match_graph = {},None,{},None
    for key in settings:
        kind,s,g,w=key
        if key==IDENTITY:
            result = l if post else torch.as_tensor(posterior(logits,TEMP),device="cuda")
        else:
            z=a/s
            if kind=="temperature":
                result=sinkhorn(z)
            elif kind=="fractional":
                result=fractional(z,g)
            elif kind=="bethe":
                if graph is None:
                    graph=support(a,64)
                result=bethe(z,graph)
            else:
                if s not in sk:
                    sk[s]=sinkhorn(z)
                if (s,g) not in gumbel:
                    if match_graph is None:
                        match_graph=support(a,100)
                    gumbel[s,g]=gumbel_matching(z,match_graph,g,seed)
                result=(1-w)*sk[s]+w*gumbel[s,g]
        yield key,result


def revised_pre(a,b,data,loga,logb,blend):
    """Apply the trained exp70 logistic decision to the two revised posteriors."""
    device=a.device
    idx=torch.cat([p.topk(200,dim=1,sorted=False).indices for p in (a,b)],dim=1)
    in_a=torch.zeros_like(a,dtype=torch.bool).scatter_(1,idx[:,:200],True)
    valid=torch.ones_like(idx,dtype=torch.bool)
    valid[:,200:]=~in_a.gather(1,idx[:,200:])
    a0,b0=[p.gather(1,idx) for p in (loga,logb)]
    ranks=[(p.argsort(dim=1,descending=True).argsort(dim=1).gather(1,idx)+1).log() for p in (a,b)]
    q,g=[torch.as_tensor(data[k],device=device) for k in ("q","g")]
    cos = (torch.nn.functional.normalize(q)@torch.nn.functional.normalize(g).T).gather(1,idx)
    agreement=(a*b).sqrt().sum(1,keepdim=True)
    gap=b0-a0
    x=torch.stack([a0,b0,*ranks,gap.square(),cos,gap*agreement,
                   gap*loga.amax(1,keepdim=True),gap*logb.amax(1,keepdim=True)],dim=-1)
    center,scale,coef=[torch.as_tensor(data[k],device=device,dtype=torch.float32) for k in ("feature_mean","feature_scale","coef")]
    w=(x@ (coef/scale) - (center*coef/scale).sum()).masked_fill(~valid,-torch.inf).softmax(1)
    original=blend.gather(1,idx)
    mass=(original*valid).sum(1,keepdim=True)
    rows,columns=torch.where(valid)
    new=blend.clone()
    new[rows,idx[rows,columns]]=(.5*original+.5*w*mass)[rows,columns]
    return new


def candidates():
    return [IDENTITY,*[("temperature", s,0.,0.) for s in SCALE],
            *[("fractional",s,g,0.) for s in SCALE for g in (-.2,-.35,-.5,-.65)],
            *[("bethe",s,0.,0.) for s in SCALE],
            *[("gumbel_blend",1.,g,w) for g in (.5,1.) for w in (.25,.5,.75)]]


def evaluate(path,scorer,settings,seed):
    with np.load(path,allow_pickle=False) as archive:
        keys=("L_base","L_other","P_rescore","P_blend","q","g","feature_mean","feature_scale","coef")
        data={k:archive[k] for k in keys}
    labels=np.arange(data["L_base"].shape[0])
    assert len(labels)==2408 and data["L_base"].shape==data["L_other"].shape==(2408,2408)
    original=data["P_rescore"]
    base_choice=(original@scorer.utility.cpu().numpy().T).argmax(1)
    base=scorer.evaluate(torch.as_tensor(original,device="cuda"),labels,base_choice)
    complete={}
    for mode in MODES:
        if IDENTITY in settings[mode]:
            complete[mode,IDENTITY]=base

    rerank=set(settings["pre_rescore"])-{IDENTITY}
    direct=set(settings["direct_pre_rescore"])-{IDENTITY}
    keys=sorted(rerank|direct)
    left=variants(data["L_base"],False,keys,seed)
    right=variants(data["L_other"],False,keys,seed+105)
    for (name,a),(other,b) in zip(left,right,strict=True):
        assert name==other
        loga,logb = [p.clamp_min(1e-30).log() for p in (a,b)]
        blend=(.85*loga+.15*logb).softmax(1)
        if name in rerank:
            complete["pre_rescore",name]=scorer.evaluate(revised_pre(a,b,data,loga,logb,blend),labels)
        if name in direct:
            complete["direct_pre_rescore",name]=scorer.evaluate(blend,labels)
    for name,p in variants(original,True,[k for k in settings["post_rescore"] if k!=IDENTITY],seed+211):
        complete["post_rescore",name]=scorer.evaluate(p,labels)
    return complete, base_choice


def summary(values,selected,baseline):
    rows={}
    for mode, keys in selected.items():
        for key in keys:
            score=np.mean(values[mode,key],axis=0)
            mice=np.asarray(values[mode,key]).reshape(2,3,4,2408).mean((1,3))
            rows[f"{mode}/{key[0]}"]={
                "settings":key,"ocf":float(score[0].mean()),"base_ocf":float(baseline[0].mean()),
                "nll":float(score[1].mean()),"top1":float(score[2].mean()),"recall100":float(score[3].mean()),
                "m1_ocf":float(mice[0,0]),"m2_ocf":float(mice[1,0]),
                **paired_sample_bootstrap_z(score[0],baseline[0],seed=9900),
            }
    return rows


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    out=OUT/"REPORT_exp70_permutation.json"
    report=json.loads(out.read_text()) if out.exists() else {
        "experiment":"EXP99_Task3_exp70_matrix_recovery","tag":"TRANSDUCTIVE","ALLOW_KAGGLE_SUBMIT":False,"folds":{},
        "inner_reranker":"Exact exp70 feature design; the two available repeats within each inner LORO use leave-source-day-out ranking training."
    }
    report["runtime"] = {"numpy":np.__version__,"torch":torch.__version__,
                         "kernel":"exp70 exact binary known and unseen glyph rasters"}
    for f in range(2):
        if str(f) in report["folds"]:
            if report["folds"][str(f)]["decision"]=="stop":
                break
            continue
        fold=ArchivedFold(f)
        sc=Scores(fold.utility3,fold.pixels,fold.pixels)
        latest_memo(sc,fold)
        baseline,changed,per_block=[],0,[]
        outer=list(recover(fold,False))
        assert len(outer)==6
        for path in outer:
            block,choice=evaluate(path,sc,{m:[IDENTITY] for m in MODES},9901)
            baseline.append(block[("post_rescore",IDENTITY)])
            with np.load(path,allow_pickle=False) as z:
                mouse, day = str(z["mouse"]), str(z["session"])
            j=list(fold.split.train_sessions).index(day)
            with np.load(RUNS/"exp70_union_reranker"/f"f{f}_{mouse}.npz",allow_pickle=False) as r:
                mismatch=int((fold.ids[choice]!=r["pred"][j*2408:(j+1)*2408]).sum())
                changed+=mismatch
                per_block.append({"mouse":mouse,"session":day,"choice_mismatches":mismatch,
                                  "ocf":float(block[("post_rescore",IDENTITY)][0].mean()),
                                  "archived_ocf":float(r["score"][j*2408:(j+1)*2408].mean())})
        control=np.mean(baseline,axis=0)
        target=json.loads((RUNS/"exp70_union_reranker"/f"f{f}.json").read_text())["ocf_vs_base"]["candidate"]
        parity={"expected":target,"observed":float(control[0].mean()),"choice_mismatches":changed,"queries":14448,"blocks":per_block}
        report[f"f{f}_parity"]=parity
        atomic_json(out,report)
        upload(f,"outer",outer,report)
        if abs(parity["observed"]-target)>=.001:
            report["status"]="blocked_exp70_baseline_parity"
            atomic_json(out,report)
            break
        print(f"f{f} exp70 restored exact OCF {control[0].mean():.6f}; {changed} identity changes",flush=True)
        atomic_json(out,report)
        options=candidates()
        saved=OUT/f"exp70_permutation_inner_f{f}.json"
        tuning=json.loads(saved.read_text()) if saved.exists() else {"blocks":[]}
        for i,path in enumerate(recover(fold,True)):
            if i<len(tuning["blocks"]):
                continue
            block,_=evaluate(path,sc,{m:options for m in MODES},10000+f*20+i)
            tuning["blocks"].append({"path":path.name,"ocf":[[mode,key,float(v[0].mean())] for (mode,key),v in block.items()]})
            atomic_json(saved,tuning)
            print(f"Checkpoint f{f} inner {i+1}/18",flush=True)
        assert len(tuning["blocks"])==18
        upload(f,"inner",[CACHE/b["path"] for b in tuning["blocks"]],report)
        atomic_json(out,report)
        outcomes=defaultdict(list)
        for block in tuning["blocks"]:
            for mode,key,ocf in block["ocf"]:
                outcomes[mode,tuple(key)].append(ocf)
        selected={mode:[] for mode in MODES}
        for mode in MODES:
            ref=np.mean(outcomes[mode,IDENTITY])
            for arm in ("temperature","fractional","bethe","gumbel_blend"):
                k=max((k for k in options if k[0]==arm),key=lambda k:np.mean(outcomes[mode,k]))
                selected[mode].append(k if np.mean(outcomes[mode,k])>ref else (arm,0,0.,0.))
        values=defaultdict(list)
        for i,path in enumerate(outer):
            active={m:[k for k in keys if k[1]>0] for m,keys in selected.items()}
            block,_=evaluate(path,sc,active,11800+f*10+i)
            for mode,keys in selected.items():
                for k in keys:
                    values[mode,k].append(block[mode,k] if k[1]>0 else baseline[i])
        scores=summary(values,selected,control)
        passed=any(r["delta_mean"]>=.15 and r["z"]>=2 for r in scores.values())
        report["folds"][str(f)]={"queries":14448,"metrics":scores,
                                "decision":"confirm" if f==0 and passed else "stop" if f==0 else "complete"}
        report["status"]="completed_both_folds" if f else ("fold0_passed" if passed else "fold0_gate_not_met")
        atomic_json(out,report)
        if not f and not passed:
            break


if __name__=="__main__":
    main()
