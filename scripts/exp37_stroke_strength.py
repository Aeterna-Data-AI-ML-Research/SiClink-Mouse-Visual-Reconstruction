"""Calibrate grayscale stroke strength against the expected local contour energy."""
import argparse
import json
import multiprocessing as mp
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp

from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import read_recording,latency_features,prepare_stimuli
from scripts.exp35_residual_metric import view,normalized
from scripts.supervise_exp32 import RUNS
from siclink.metrics import eval_ocf_uint8
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def contour_energy(images):
    out=[]
    for batch in np.array_split(images,max(1,(len(images)+127)//128)):
        x=batch.astype('f')/255
        pooled=np.zeros_like(x)
        for sigma in (1.,2.):
            xx,xy,yy=[gaussian_filter(x,(0,sigma,sigma),order=o) for o in ((0,2,0),(0,1,1),(0,0,2))]
            e=xx*xx+yy*yy+2*xy*xy
            pooled+=sigma**2*gaussian_filter(e,(0,2.,2.))
        out.append(pooled)
    return np.concatenate(out)


def calibrate(fit,kernel,task):
    candidates=np.array([.10,.16,.25,.40,.65,1.])
    losses=np.zeros(len(candidates))
    def update(source,trial,session):
        _,_,l=view(source,trial,kernel,session)
        z,_=normalized(l)
        for i,t in enumerate(candidates):
            losses[i]+=np.mean(logsumexp(z/t,axis=1)-z.diagonal()/t)
    if task=='t2':
        for si,x in enumerate(fit):
            update(fit[:si]+fit[si+1:],x,None)
    else:
        # One held repeat per training day; rotate which repeat is held to break ties.
        for si in range(len(fit)):
            rep=si%3
            source=[np.delete(x,rep,axis=1) for x in fit]
            update(source,fit[si][:,rep:rep+1],si)
    return float(candidates[np.argmin(losses)])


def render(logits,temp,chosen,known_energy,output_energy,bank):
    p=posterior(logits,temp)
    top=np.argpartition(p,-min(24,len(p)),axis=1)[:,-min(24,len(p)):]
    out=[]
    for row,cand in enumerate(top):
        weights=p[row,cand]
        weights=weights/weights.sum()
        expected=np.einsum('i,ijk->jk',weights,known_energy[cand])
        current=output_energy[chosen[row]]
        # Native directional contour energy scales quadratically with image intensity.
        multiplier=np.sqrt((expected+.00015)/(current+.00015))
        multiplier=gaussian_filter(np.clip(multiplier,.6,1.),1.25)
        out.append(np.rint(bank[chosen[row]]*(.15+.85*multiplier)).astype('B'))
    return np.stack(out)


def exact_pair(pair):
    p,g=pair
    return eval_ocf_uint8(p[None],g[None],device='cpu')[0]


def evaluate(fold,tasks):
    paths=load_paths()
    out=RUNS/'exp37_stroke_strength'
    pics=np.load(paths.official/'train/pictures.npz')['images']
    pix=((pics>=128)*255).astype('B')
    sp=make_fold_splits(pics,seed=0)[fold]
    ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),len(ids)*3)==(340,2408,7224)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    base_energy=contour_energy(pix)
    entries=json.loads((paths.official/'catalog.json').read_text())['blocks']
    refroot=RUNS/'exp32_challenger'
    by_task={t:[] for t in tasks}
    for mi,mouse in enumerate(('mice1','mice2')):
        names=[*sp.train_sessions,sp.heldout_session]
        raw=[read_recording(paths.official,next(e for e in entries if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,n)))[0][ids] for n in names]
        source=[x[:,:3] for x in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in source]
        fit=[latency_features(x,p) for x,p in zip(source,profiles)]
        for task in tasks:
            name=f'{task}_latency_combo_f{fold}'
            meta=json.loads((refroot/(name+'.json')).read_text())[mi]
            with np.load(refroot/(name+'.npz')) as z:
                targets=z[f'truth{mi}']
                original=z[f'scores{mi}']
                chosen=z[f'pred{mi}']
            bank=pix
            energies=base_energy
            if task=='t3':
                with np.load(refroot/f'latency_combo_bank_f{fold}_{meta["composite_bank"]}.npz') as z:
                    extra=np.unpackbits(z['packed'],axis=2)*255
                if len(extra):
                    bank=np.concatenate([pix,extra])
                    energies=np.concatenate([base_energy,contour_energy(extra)])
            temp=calibrate(fit,kernel,task)
            if task=='t2':
                q=[(None,latency_features(raw[-1],np.mean(profiles,0)))]
            else:
                q=[(si,latency_features(x[:,3:4],p)) for si,(x,p) in enumerate(zip(raw[:3],profiles))]
            batches=[]
            for i,(si,x) in enumerate(q):
                _,_,l=view(fit,x,kernel,si)
                subset=chosen[i*len(ids):(i+1)*len(ids)]
                batches.append(render(l,temp,subset,base_energy[ids],energies,bank))
            images=np.concatenate(batches)
            changed=np.any(images!=bank[chosen],axis=(1,2))
            score=original.copy()
            with mp.get_context('spawn').Pool(6) as pool:
                score[changed]=pool.map(exact_pair,zip(images[changed],pix[targets[changed]]),chunksize=12)
            a=score.reshape(-1,len(ids)).mean(0)
            b=original.reshape(-1,len(ids)).mean(0)
            by_task[task].append((a,b))
            print(task,fold,mouse,temp,round(float(changed.mean()),3),round(float((a-b).mean()),3),flush=True)
    for task,pairs in by_task.items():
        a,b=np.mean(np.asarray(pairs),axis=0)
        res=dict(ocf=float(a.mean()),base=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=37))
        (out/f'{task}_f{fold}.json').write_text(json.dumps(res,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,required=True)
    p.add_argument('--tasks',nargs='+',required=True)
    a=p.parse_args()
    evaluate(a.fold,a.tasks)
