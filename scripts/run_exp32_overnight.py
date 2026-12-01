"""Exact-OCF overnight research on unseen-glyph encoding and closed-set transfer."""
import argparse
import json
import time
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from scipy.ndimage import gaussian_filter

from scripts.run_exp29_gain39_timing import gain_ll, load_train
from siclink.exp28_krr_assign.features import assign, glyph_features, krr, reliability, sqdist
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def rich_features(bank):
    coarse=gaussian_filter(bank,(0,4,4))[:,4::8,4::8].reshape(len(bank),-1)
    out=[glyph_features(bank),coarse]
    xx,xy,yy=[gaussian_filter(bank,(0,4,4),order=order) for order in ((0,2,0),(0,1,1),(0,0,2))]
    for a in np.arange(4)*np.pi/4:
        c,s=np.cos(a),np.sin(a)
        v=c*c*xx+2*s*c*xy+s*s*yy
        out.append(gaussian_filter(v*v,(0,6,6))[:,4::8,4::8].reshape(len(bank),-1))
    return np.concatenate(out,axis=1)


def make_kernel(f,ids,unknown,metric=None):
    f=(f-f[ids].mean(0))/(f[ids].std(0)+1e-6)
    def rbf(x):
        train=x[ids]
        d=sqdist(train,train)
        gamma=1/(2*np.median(d))
        return np.exp(-gamma*d).astype('d'),np.exp(-gamma*sqdist(x[unknown],train)).astype('d')
    tt,ct=rbf(f)
    if metric is not None:
        # Supervised ridge map is fitted only on known training glyphs and their spikes.
        x=f[ids].astype('d')
        coef=solve(x.T@x+len(x)*np.eye(x.shape[1]),x.T@metric,assume_a='pos')
        y=f@coef
        t,c=rbf(y)
        tt=.5*(tt+t)
        ct=.5*(ct+c)
    h=np.random.default_rng(1).permutation(len(ids))
    return dict(K_tt=tt,K_ct=ct,K_inv=np.linalg.inv(tt+np.eye(len(ids))),lam=1.,
                HA=h[:len(h)//2],HB=h[len(h)//2:])


def standard(x):
    return (x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-8)


def geometry(anchor,obs):
    # Coordinates are similarities to known glyph responses. Training repeats set the scale.
    x=2*np.sqrt(anchor+.375)
    mean=x.mean(0)
    scale=np.maximum(x.std(0),.15)
    x=(x-mean)/scale
    q=(2*np.sqrt(obs+.375)-mean)/scale
    return standard(q@x.T)


def gaussian_weight(mode):
    return {'gaussian_strong':1.5,'calibrated_gauss':1.5,'gaussian_only':None}.get(mode,.5)


def decode_joint(counts,rates,weights,anchors,mode,aux=None,predictive=None,state=None,utility=None,n_repeat=4,sessions_per_mouse=None):
    from scripts.exp32_count_dispersion import dispersion_score
    def likelihood(x,r,w):
        if mode in ('dispersion','dispersion_weak'):
            return dispersion_score(x,r,w,4,.25 if mode=='dispersion_weak' else 1.)
        return gain_ll(x,r,w)
    ll=[likelihood(x,r,w) for x,r,w in zip(counts,rates,weights)]
    if aux:
        from scripts.exp32_gaussian import add_evidence
        ll=[add_evidence(l,o,gaussian_weight(mode)) for l,o in zip(ll,aux)]
    if predictive:
        from scripts.exp32_predictive import combine
        ll=[combine(l,model.score(c,r),mode) for l,model,c,r in zip(ll,predictive,counts,rates)]
    if state:
        from scripts.exp32_state import conditional_score
        ll=[conditional_score(x,r,w,g) for (x,g),r,w in zip(state,rates,weights)]
    A=[assign(l) for l in ll]
    per_mouse=sessions_per_mouse or len(A)//2
    # Fit normalization and all cross-block affinities without using hidden item correspondences.
    messages={}
    if mode=='cca_joint':
        from scripts.exp32_shared_glyph import affinities
        messages=affinities(anchors,counts)
    if mode in ('joint','within'):
        signatures=[geometry(a,c/4) for a,c in zip(anchors,counts)]
        for i,qi in enumerate(signatures):
            for j,qj in enumerate(signatures):
                if i==j or (mode=='within' and i//per_mouse!=j//per_mouse):
                    continue
                affinity=standard(qi@qj.T/qi.shape[1])
                messages[i,j]=softmax(2.*affinity,axis=1)
    final_scores=list(ll)
    for _ in range(20):
        changes=0
        for i in range(len(A)):
            related=[j for j in range(len(A)) if j!=i and j//per_mouse==i//per_mouse]
            empirical=np.zeros_like(rates[i])
            for j in related:
                response=np.empty_like(rates[i])
                response[A[j]]=counts[j]/n_repeat
                empirical+=response*((counts[i].mean(0)+.001)/(counts[j].mean(0)+.001))
            mix=.8*rates[i]+.2*empirical/len(related)
            score=likelihood(counts[i],mix,weights[i])
            if state:
                x,g=state[i]
                score=conditional_score(x,mix,weights[i],g)
            if predictive:
                score=combine(score,predictive[i].score(counts[i],mix),mode)
            if aux:
                score=add_evidence(score,aux[i],gaussian_weight(mode))
            if messages:
                peers=[j for j in range(len(A)) if (i,j) in messages]
                votes=np.mean([messages[i,j][:,np.argsort(A[j])] for j in peers],axis=0)
                score=score+.3*score.std(1,keepdims=True)*standard(np.log(votes+1e-8))
            final_scores[i]=score
            new=assign(score)
            changes+=np.count_nonzero(new!=A[i])
            A[i]=new
        if not changes:
            break
    if utility is not None:
        from scripts.exp32_expected_ocf import decode
        return [decode(score,utility,.12 if mode=="mbr_sharp" else .30) for score in final_scores]
    return A


def session_cubes(blocks,mouse,split,n):
    out=[]
    for s in [*split.train_sessions,split.heldout_session]:
        b=blocks[mouse,s]
        order=np.lexsort((b['ids'].astype(str),b['y']))
        assert np.array_equal(b['y'][order],np.repeat(np.arange(n),4))
        out.append(b['X'][order].reshape(n,4,-1))
    return out


def predictions(f,pics,split,blocks,fold,arm,tasks,neural=None,blend=.5,edges=None,decoder=None,early=None,fit_sessions=3,fit_repeats=3,atlas=None,expanded=False,repeat_order=None):
    if (fit_sessions!=3 or fit_repeats!=3) and not expanded:
        assert tasks==["t1"] and neural is None
    decoder=decoder or ("gaussian" if arm in ("latent_gauss","radicals","posterior_glyph","posterior_parts","latency_gauss","latency_combo") else arm)
    ids,unknown=split.seen_targets,split.unseen_targets
    if expanded:
        assert len(ids)==len(pics)==2748 and len(unknown)==0 and set(tasks)<={'t2','t3'}
    else:
        assert (len(unknown),len(ids),3*len(ids))==(340,2408,7224)
    use_mbr=decoder in ('mbr_sharp','mbr_soft')
    if use_mbr:
        from scripts.exp32_expected_ocf import decode,image_utility
        utility=image_utility()
        seen_utility=utility[np.ix_(ids,ids)]
    def decide(logits):
        if use_mbr:
            return decode(logits,seen_utility,.12 if decoder=='mbr_sharp' else .30)
        return assign(logits)
    base_kernel=make_kernel(f,ids,unknown)
    if arm=='latent_gauss':
        from scripts.supervise_exp32 import RUNS,HOME_RUN,launch
        path=RUNS/'exp32_latent'/f'f{fold}'/'embedding.npy'
        if not path.exists():
            assert launch(['scripts/train_exp32_latent.py','--fold',str(fold)],HOME_RUN/f'latent_fit_f{fold}.log')
        z=np.load(path)
        z=(z-z[ids].mean(0))/np.maximum(z[ids].std(0),.1)
        d=sqdist(z[ids],z[ids])
        gamma=1/(2*np.median(d))
        tt=.5*(base_kernel['K_tt']+np.exp(-gamma*d))
        ct=.5*(base_kernel['K_ct']+np.exp(-gamma*sqdist(z[unknown],z[ids])))
        base_kernel.update(K_tt=tt,K_ct=ct,K_inv=np.linalg.inv(tt+np.eye(len(tt))))
    if edges is not None and arm in ('edge','patch'):
        from scripts.exp32_glyph_banks import local_kernel
        tt,ct=local_kernel(edges,ids,unknown,arm=='patch')
        base_kernel['K_tt']=.5*(base_kernel['K_tt']+tt)
        base_kernel['K_ct']=.5*(base_kernel['K_ct']+ct)
        base_kernel['K_inv']=np.linalg.inv(base_kernel['K_tt']+np.eye(len(ids)))
    if arm=='stack':
        from scripts.exp32_template_stack import Smoothers,open_rates,single_rates,crossday_rates
        smoother=Smoothers(base_kernel)
    counts,rates,weights,anchors,truth=[],[],[],[],[]
    by_task={t:[] for t in tasks}
    aux=[]
    predictive_open=[]
    state_open=[]
    for mi,mouse in enumerate(('mice1','mice2')):
        sessions=session_cubes(blocks,mouse,split,len(pics))
        if repeat_order is not None:
            sessions=[cube[:,repeat_order] for cube in sessions]
        fit=[x[ids,:fit_repeats] for x in sessions[:fit_sessions]]
        means=[x.mean(1) for x in fit]
        gains=[m.mean(0) for m in means]
        if decoder=='early_state':
            from scripts.exp32_state import EarlyState,conditional_score
            early_cubes=session_cubes(early,mouse,split,len(pics))
            if repeat_order is not None:
                early_cubes=[cube[:,repeat_order] for cube in early_cubes]
            early_fit=[x[ids,:fit_repeats] for x in early_cubes[:fit_sessions]]
            early_models=[EarlyState(e,x) for e,x in zip(early_fit,fit)]
        if arm=='stack':
            stacked_open=open_rates(fit,smoother) if 't1' in tasks else None
            stacked_single=single_rates(fit,smoother) if 't3' in tasks else None
        kernel=base_kernel
        if arm=='local':
            from scripts.exp32_local_readout import fit_local_rates
            local=fit_local_rates(edges,ids,unknown,np.concatenate(means,axis=1))
            local=np.stack(np.split(local,fit_sessions,axis=1),axis=1)
            nr=np.empty((len(pics),fit_sessions,fit[0].shape[-1]))
            nr[ids],nr[unknown]=local[:len(ids)],local[len(ids):]
        if arm in ('metric','metric_joint'):
            target=np.concatenate([(m-m.mean(0))/np.sqrt(g+.1) for m,g in zip(means,gains)],1)
            kernel=make_kernel(f,ids,unknown,target)
        use_predictive=decoder in ('predictive','predictive_mix')
        if use_predictive:
            from scripts.exp32_predictive import unseen_models,single_models,day_model,combine
            pw=[reliability(m,x[:,0],kernel,power=.5) for m,x in zip(means,fit)]
            if 't1' in tasks:
                predictive_open.extend(unseen_models(fit,kernel,pw))
            if 't3' in tasks:
                ps=single_models(fit,kernel,pw)
        if decoder in ('gaussian','cca_joint','gaussian_strong','calibrated_gauss','gaussian_only'):
            from scripts.exp32_gaussian import GaussianEncoder,add_evidence
            if decoder=='calibrated_gauss':
                from scripts.exp32_calibrated_gaussian import CalibratedGaussian
                gaussian=CalibratedGaussian(fit,kernel)
            else:
                gaussian=GaussianEncoder(fit,kernel)
        pool,pc=krr(np.mean([m/np.maximum(g,.001) for m,g in zip(means,gains)],0),kernel)
        t3pred=[]
        units=fit[0].shape[-1]//6
        if neural is not None:
            offset=0 if mi==0 else neural.shape[2]-units
            nr=neural[:,:,offset:offset+units,:].reshape(len(pics),3,-1)
            assert np.isfinite(nr).all() and np.min(nr)>0
        for si,(x,m,g,sess) in enumerate(zip(fit,means,gains,sessions)):
            rt,rc=krr(m,kernel)
            w=reliability(m,x[:,0],kernel,power=.5)
            if 't1' in tasks:
                rng=np.random.default_rng(3200+100*fold+10*mi+si)
                order=rng.permutation(len(unknown))
                counts.append(sess[unknown[order]].sum(1))
                truth.append(unknown[order])
                r1=.5*(rc+pc*g)
                if neural is not None or arm=='local':
                    r1=(1-blend)*r1+blend*nr[unknown,si]
                if arm=='stack':
                    r1=stacked_open[si]
                rates.append(r1)
                weights.append(w)
                anchors.append(m)
                if decoder=='early_state':
                    state_open.append((sess[unknown[order]],early_models[si].gains(early_cubes[si][unknown[order]])))
                if decoder in ('gaussian','cca_joint','gaussian_strong','calibrated_gauss','gaussian_only'):
                    aux.append(gaussian.likelihood(sess[unknown[order]],si,True,w))
            if 't3' in tasks:
                r3=.5*(rt+pool*g)
                if neural is not None or arm=='local':
                    r3=(1-blend)*r3+blend*nr[ids,si]
                if arm=='stack':
                    r3=stacked_single[si]
                l3=gain_ll(sess[ids,3],r3,w)
                if decoder in ('dispersion','dispersion_weak'):
                    from scripts.exp32_count_dispersion import dispersion_score
                    l3=dispersion_score(sess[ids,3],r3,w,1,.25 if decoder=='dispersion_weak' else 1.)
                if decoder in ('gaussian','cca_joint','gaussian_strong','calibrated_gauss','gaussian_only'):
                    l3=add_evidence(l3,gaussian.likelihood(sess[ids,3:4],si,False,w),gaussian_weight(decoder))
                if use_predictive:
                    l3=combine(l3,ps[si].score(sess[ids,3],r3),decoder)
                if decoder=='early_state':
                    l3=conditional_score(sess[ids,3:4],r3,w,early_models[si].gains(early_cubes[si][ids,3:4]))
                if decoder=='rank8':
                    from scripts.run_exp29_gain39_t3 import population_correction
                    l3+=population_correction(x,sess[ids,3],r3,w)
                t3pred.extend(atlas.choose(l3) if atlas is not None else ids[decide(l3)])
        if 't3' in tasks:
            by_task['t3'].append((np.asarray(t3pred),np.tile(ids,fit_sessions)))
        if 't2' in tasks:
            m=np.mean(means,0)
            r=.75*krr(m,kernel)[0]+.25*m
            if neural is not None or arm=='local':
                r=(1-blend)*r+blend*nr[ids].mean(1)
            w=reliability(m,np.mean([x[:,0] for x in fit],0),kernel,power=.75)
            c=sessions[-1][ids].sum(1)
            r*=np.clip((c.mean(0)/4+.001)/(r.mean(0)+.001),.25,4)
            if decoder in ('transport','transport_full'):
                from scripts.exp32_session_transport import transport_rates
                r=transport_rates(r,fit,sessions[-1][ids],shrink=.5 if decoder=='transport' else 1.)
            if decoder=='day_contrast':
                from scripts.exp32_state import calibrate_day
                r=calibrate_day(fit,sessions[-1][ids],r,kernel)
            if arm=='stack':
                r=crossday_rates(fit,smoother,sessions[-1][ids])
            l2=gain_ll(c,r,w)
            if decoder in ('dispersion','dispersion_weak'):
                from scripts.exp32_count_dispersion import dispersion_score
                l2=dispersion_score(c,r,w,4,.25 if decoder=='dispersion_weak' else 1.)
            if decoder in ('gaussian','cca_joint','gaussian_strong','calibrated_gauss','gaussian_only'):
                l2=add_evidence(l2,gaussian.likelihood(sessions[-1][ids],None,False,w),gaussian_weight(decoder))
            if decoder=='day_mixture' or arm=='latency_combo':
                from scripts.exp32_day_mixture import evidence
                from scripts.exp32_gaussian import add_evidence
                l2=add_evidence(gain_ll(c,r,w),evidence(fit,sessions[-1][ids],kernel,w))
            if use_predictive:
                l2=combine(l2,day_model(fit,kernel,w).score(c,r),decoder)
            if decoder=='early_state':
                # Cross-day slopes use only source fits; target contributes its unlabeled early features.
                g=np.mean([model.gains(early_cubes[-1][ids]) for model in early_models],axis=0)
                l2=conditional_score(sessions[-1][ids],r,w,g)
            by_task['t2'].append((atlas.choose(l2) if atlas is not None and arm!='latency_combo' else ids[decide(l2)],ids))
    if 't1' in tasks:
        mode='joint' if decoder=='metric_joint' else decoder
        if arm=='latency_combo':
            mode='gaussian_strong'
        pred=decode_joint(counts,rates,weights,anchors,mode,aux,predictive_open,state_open,utility[np.ix_(unknown,unknown)] if use_mbr else None)
        for mi in range(2):
            ix=slice(fit_sessions*mi,fit_sessions*(mi+1))
            by_task['t1'].append((np.concatenate([unknown[a] for a in pred[ix]]),np.concatenate(truth[ix])))
    return by_task


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',nargs='+',type=int,required=True)
    parser.add_argument('--arms',nargs='+',required=True,choices=('base','within','joint','metric','metric_joint','spatial','edge','patch','transport','transport_full','local','rank8','dispersion','dispersion_weak','gaussian','stack','predictive','predictive_mix','early_state','day_contrast','mbr_sharp','mbr_soft','cca_joint','gaussian_strong','latent_gauss','radicals','posterior_glyph','posterior_parts','latency_gauss','day_mixture','calibrated_gauss','gaussian_only','latency_combo'))
    parser.add_argument('--tasks',nargs='+',required=True,choices=('t1','t2','t3'))
    parser.add_argument('--out',default='exp32_overnight')
    parser.add_argument('--epoch',type=int,default=90)
    parser.add_argument('--seeds',type=int,nargs='+',default=[32])
    parser.add_argument('--blend',type=float,default=.5)
    parser.add_argument('--prior',action='store_true')
    parser.add_argument('--decoder',choices=['gaussian','transport','transport_full','rank8','joint','within','dispersion','dispersion_weak','predictive','predictive_mix','early_state','day_contrast','mbr_sharp','mbr_soft','cca_joint','gaussian_strong'])
    parser.add_argument('--baselines',default=None)
    args=parser.parse_args()
    paths=load_paths()
    out=paths.runs/args.out
    out.mkdir(exist_ok=True)
    import fcntl
    writer=(out/'writer.lock').open('a')
    fcntl.flock(writer,fcntl.LOCK_EX)
    demo=next(iter(load_train(paths.demo).values()))['X']
    ds=[demo+1]*6
    for a in ('base','joint'):
        q=decode_joint(ds,ds,[np.ones(demo.shape[1])]*6,ds,a)
        assert all(np.array_equal(np.sort(i),np.arange(len(demo))) for i in q)
    pics=np.load(paths.official/'train/pictures.npz')['images']
    pixel=((pics>=128)*255).astype('B')
    f=rich_features(pixel.astype('f')/255)
    edges=None
    if any(a in ('edge','patch','local') for a in args.arms):
        from scripts.exp32_glyph_banks import edge_maps
        assert np.isfinite(edge_maps(np.load(paths.demo/'train/pictures.npz')['images'][:2].astype('f')/255)).all()
        edges=edge_maps(pixel.astype('f')/255)
    early=None
    if 'early_state' in args.arms or args.decoder=='early_state':
        from scripts.exp32_state import early_sessions
        assert early_sessions(paths.demo)
        early=early_sessions(paths.official)
    blocks=load_train(paths.official)
    splits=make_fold_splits(pics,seed=0)
    memo=ExactPairOCFMemo(paths.runs/'exp30_crossfit_noise'/'exact_pairs.npz')
    # Read completed reference caches before scoring new pairs; each output has a single writer.
    sources=[paths.runs/d/'exact_pairs.npz' for d in ('exp30_t2_noise_transfer','exp31_t2','exp31_t3')]
    sources.extend(sorted(paths.runs.glob('exp32*/exact_pairs.npz')))
    for source in sources:
        if source.exists() and source.parent!=out:
            try:
                other=ExactPairOCFMemo(source)
                memo._dict.update(other._dict)
            except (OSError,ValueError,EOFError,BadZipFile):
                pass
    memo.path=out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    for fold in args.folds:
        for arm in args.arms:
            label=arm if arm!='spatial' else f'spatial_e{args.epoch}_b{args.blend}_s'+'-'.join(map(str,args.seeds))
            if args.prior and arm=='spatial':
                label+='_prior'
            if args.decoder:
                label+='__'+args.decoder
            tasks=[t for t in args.tasks if not (out/f'{t}_{label}_f{fold}.json').exists()]
            if not tasks:
                continue
            neural=None
            if arm=='spatial':
                directory='exp32_spatial_prior' if args.prior else 'exp32_spatial'
                files=[paths.runs/directory/f'f{fold}_s{seed}'/f'rates_e{args.epoch}.npy' for seed in args.seeds]
                neural=np.mean([np.load(p) for p in files],axis=0)
            atlas=None
            if arm in ('radicals','posterior_glyph','posterior_parts') or (arm=='latency_combo' and 't3' in tasks):
                from scripts.exp32_radicals import RadicalAtlas
                assert arm=='latency_combo' or set(tasks)<= {'t2','t3'}
                temp,gain={'radicals':(.20,.03),'posterior_glyph':(.20,np.inf),'posterior_parts':(.45,.008),'latency_combo':(.20,.03)}[arm]
                atlas=RadicalAtlas(pixel,splits[fold].seen_targets,temp,gain)
            task_blocks=blocks
            if arm in ('latency_gauss','latency_combo'):
                from scripts.exp32_latency import blocks as aligned_blocks
                task_blocks=aligned_blocks(paths.official,splits[fold])
            result=predictions(f,pics,splits[fold],task_blocks,fold,arm,tasks,neural,args.blend,edges if arm in ('edge','patch','local') else None,args.decoder,early,atlas=atlas)
            score_bank=pixel if atlas is None else atlas.bank()
            score_memo=memo
            if atlas is not None:
                # Composite IDs belong only to this fold/arm. Never insert them into
                # the shared glyph-pair cache, whose keys are original image indices.
                import hashlib
                composite=score_bank[len(pixel):]
                bank_id=hashlib.blake2b(composite.tobytes(),digest_size=6).hexdigest()
                score_memo=ExactPairOCFMemo(out/f'{arm}_pairs_f{fold}_{bank_id}.npz')
                score_memo._dict.update(memo._dict)
                np.savez_compressed(out/f'{arm}_bank_f{fold}_{bank_id}.npz',packed=np.packbits(composite,axis=2))
            for task,groups in result.items():
                arrays={}
                records=[]
                ref=out/f'{task}_base_f{fold}.npz'
                if args.baselines:
                    directory='exp32_overnight' if task=='t1' else 'exp32_closed'
                    ref=paths.runs/directory/ref.name
                for mi,(pred,truth) in enumerate(groups):
                    scores=eval_ocf_closed_bank(pred,truth,score_bank,score_memo,n_workers=6)
                    # Average the three independently shuffled Task 1 sessions per glyph for inference.
                    if task=='t1':
                        ix=np.argsort(truth.reshape(3,340),axis=1)
                        clustered=np.take_along_axis(scores.reshape(3,340),ix,axis=1).mean(0)
                    else:
                        clustered=scores
                    arrays[f'pred{mi}']=pred
                    arrays[f'truth{mi}']=truth
                    arrays[f'scores{mi}']=clustered
                    item=dict(n=len(clustered),predictions=len(pred),ocf=float(scores.mean()),accuracy=float((pred==truth).mean()))
                    if atlas is not None:
                        item['composite_bank']=bank_id
                        item['composite_fraction']=float(np.mean(pred>=len(pixel)))
                    if arm!='base':
                        with np.load(ref) as saved:
                            assert np.array_equal(truth,saved[f'truth{mi}'])
                            item.update(paired_sample_bootstrap_z(clustered,saved[f'scores{mi}'],seed=42))
                    records.append(item)
                name=f'{task}_{label}_f{fold}'
                np.savez_compressed(out/(name+'.npz'),**arrays)
                (out/(name+'.json')).write_text(json.dumps(records,indent=2))
                print(name,[(round(x['ocf'],3),round(x.get('z',0),2)) for x in records],flush=True)


def run_with_cpu_slot():
    # Two active evaluators keep the local GPU and CPU scorer within Mac memory.
    import fcntl
    slots=load_paths().runs/'exp32_overnight'
    slots.mkdir(exist_ok=True)
    while True:
        for index in range(2):
            with (slots/f'cpu_{index}.lock').open('a') as handle:
                try:
                    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                main()
                return
        time.sleep(5)


if __name__=='__main__':
    run_with_cpu_slot()
