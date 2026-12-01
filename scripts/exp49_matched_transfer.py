"""Freeze two three-task CV designs matched to the actual candidate bank's morphology."""
import argparse
import base64
import hashlib
import json
import re
import zlib
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from scripts.exp32_promoted import prepare_stimuli,predict_recordings,read_recording
from scripts.exp32_task1_agreement import estimates
from scripts.exp40_expected_utility import utility
from scripts.exp40_transfer import base_logits,counts
from scripts.exp43_matrix_completion import calibrator
from scripts.run_exp32_overnight import decode_joint
from scripts.supervise_exp32 import ROOT,RUNS,launch
from siclink.exp28_krr_assign.features import assign
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paths import load_paths

OUT=RUNS/'exp49_matched_transfer'
def banks(pix):
    path=OUT/'matched_sets.npz'
    if path.exists():
        with np.load(path) as z:
            return z['ids']
    nb=json.loads((ROOT/'notebooks/exp32_latency_reconstruction.ipynb').read_text())
    src=next(''.join(c['source']) for c in nb['cells'] if ''.join(c['source']).startswith('CAND_BITS ='))
    raw=base64.b64decode(re.search(r"CAND_BITS = ['\"]([A-Za-z0-9+/=]+)",src)[1])
    cand=np.unpackbits(np.frombuffer(zlib.decompress(raw),'B')).reshape(340,64,64)*255
    allimg=np.concatenate([pix,cand]).astype('f')/255
    coarse=allimg.reshape(-1,8,8,8,8).mean((2,4)).reshape(len(allimg),64)
    pca=PCA(n_components=12,whiten=True,random_state=49).fit(coarse[:len(pix)])
    feat=pca.transform(coarse)
    dist=cdist(feat[len(pix):],feat[:len(pix)])
    rng=np.random.default_rng(49)
    groups=[]
    for _ in range(2):
        # Randomized matching within a similar shape neighborhood, independent of spikes.
        cost=dist+rng.uniform(0,1.5,dist.shape)
        _,ix=linear_sum_assignment(cost)
        groups.append(ix)
        dist[:,ix]=1e5
    assert len(np.unique(groups))==680
    np.savez_compressed(path,ids=groups)
    return groups

def run(f,latest=False):
    resultdir=RUNS/'exp50_matched_transfer' if latest else OUT
    resultdir.mkdir(exist_ok=True)
    d=load_paths().official
    pics=np.load(d/'train/pictures.npz')['images']
    pix=((pics>=128)*255).astype('B')
    u=banks(pix)[f]
    ids=np.setdiff1d(np.arange(len(pix)),u)
    assert (len(u),len(ids),3*len(ids))==(340,2408,7224)
    matrix=utility(pix,ids,f,OUT,export=True)
    correction=calibrator(ids,matrix,OUT,f)
    release=ROOT/'notebooks/exp32_latency_reconstruction.ipynb'
    env={}
    notebook=release.read_bytes()
    for c in json.loads(notebook)['cells']:
        if 'model' in c.get('metadata',{}).get('tags',[]):
            exec(compile(''.join(c['source']),str(release),'exec'),env)
    with np.load(OUT/f'forest_f{f}.npz') as z:
        kernel,atlas=env['prepare_stimuli'](pix[ids],pix[u],True,dict(z),correction)
    np.testing.assert_allclose(kernel['image_utility'],matrix,rtol=1e-6,atol=1e-5)
    lookup={x.tobytes():i for i,x in enumerate(pix)}
    blocks=json.loads((d/'catalog.json').read_text())['blocks']
    held=[1,3][f];repeat=[0,2][f]
    days=[s for s in range(1,5) if s!=held]+[held]
    memo=ExactPairOCFMemo(RUNS/'exp43_matrix_completion'/'exact_pairs.npz')
    if latest:
        memo._dict.update(ExactPairOCFMemo(OUT/'pairs.npz')._dict)
    memo.path=resultdir/'pairs.npz'
    if memo.path.exists():memo.load()
    tasks={t:[] for t in ('t1','t2','t3')}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(d,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,f'session{s}')))[0] for s in days]
        train=[np.delete(x[ids],repeat,axis=1) for x in raw[:3]]
        truth=[u[np.random.default_rng(4900+f*100+mi*10+i).permutation(340)] for i in range(3)]
        obs=[x[t] for x,t in zip(raw,truth)]
        day=raw[-1][ids]
        single=[x[ids,repeat:repeat+1] for x in raw[:3]]
        a,b,c=env['predict_recordings'](train,obs,day,single,kernel,atlas,pix[u])
        imgs={'t1':np.concatenate(a),'t2':b,'t3':np.concatenate(c)}
        training=[counts(x) for x in train]
        rates,w,means=estimates(training,kernel,None)
        first=decode_joint([counts(x).sum(1) for x in obs],rates,w,means,'base',n_repeat=4,sessions_per_mouse=3)
        baseline={'t1':u[np.concatenate(first)],'t2':ids[assign(base_logits(training,counts(day),kernel,None))],
                  't3':ids[np.concatenate([assign(base_logits(training,counts(x),kernel,i)) for i,x in enumerate(single)])]}
        for task,tgt in [('t1',np.concatenate(truth)),('t2',ids),('t3',np.tile(ids,3))]:
            sel=np.array([lookup[x.tobytes()] for x in imgs[task]])
            pred=eval_ocf_closed_bank(sel,tgt,pix,memo,n_workers=4)
            base=eval_ocf_closed_bank(baseline[task],tgt,pix,memo,n_workers=4)
            np.savez_compressed(resultdir/f'{task}_f{f}_{mouse}.npz',scores=pred,reference=base,truth=tgt)
            ix=np.unique(tgt,return_inverse=True)[1]
            tasks[task].append(tuple(np.bincount(ix,weights=v)/np.bincount(ix) for v in (pred,base)))
    summary={};diff=[]
    for t,rows in tasks.items():
        a,b=np.mean(rows,axis=0)
        diff.append(a-b)
        summary[t]=dict(ocf=float(a.mean()),base=float(b.mean()),delta=float((a-b).mean()))
    rng=np.random.default_rng(4949+f)
    boots=np.array([(rng.choice(diff[0],340).mean()+rng.choice(diff[1]+diff[2],2408).mean())/3 for _ in range(4000)])
    summary['combined']=dict(delta=float(np.mean([v.mean() for v in diff])),ci95=np.quantile(boots,[.025,.975]).tolist())
    summary['design']=dict(held_session=held,held_repeat=repeat,selection_seed=49,
        notebook_sha256=hashlib.sha256(notebook).hexdigest())
    (resultdir/f'f{f}.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fold',type=int);p.add_argument('--latest',action='store_true');a=p.parse_args()
    if a.fold is None:
        OUT.mkdir(exist_ok=True)
        (OUT/'NOTES.md').write_text('Two frozen, disjoint sets of 340 held glyphs matched to the actual 340 candidate renderings in 12 whitened dimensions of coarse ink density. RNG 49. Test both mice, full T1/2/3. Held days 1 and 3, held repeat positions 0 and 2. Each model fits only its own source glyphs and repeats. Some recordings and glyphs also appear in earlier evaluations. This prespecified stress test changes the task mix and repeat positions, and does not recreate unknown public labels. Compare the standalone promoted notebook with the 39.449 method; no model changes based on these folds.\n')
        from scripts.supervise_exp32 import HOME_RUN,wait_path
        resultdir=RUNS/'exp50_matched_transfer' if a.latest else OUT
        resultdir.mkdir(exist_ok=True)
        if wait_path(OUT/'finished' if a.latest else HOME_RUN/'release_adapter_check.json'):
            for f in range(2):
                if not launch(['scripts/exp49_matched_transfer.py','--fold',str(f)]+(['--latest'] if a.latest else []),resultdir/f'f{f}.log'): break
            else: (resultdir/'finished').touch()
    else: run(a.fold,a.latest)
