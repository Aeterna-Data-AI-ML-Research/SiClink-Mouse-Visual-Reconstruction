"""Verify full-fold prediction quality survives arbitrary validation sample ordering."""
import json
import numpy as np
from scripts.exp32_promoted import read_recording
from scripts.supervise_exp32 import ROOT,RUNS,HOME_RUN,launch
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

def check(f):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids,u=sp.seen_targets,sp.unseen_targets
    assert (len(u),len(ids),len(ids)*3)==(340,2408,7224)
    nb=ROOT/'notebooks/exp32_latency_reconstruction.ipynb';env={}
    for c in json.loads(nb.read_text())['cells']:
        if 'model' in c.get('metadata',{}).get('tags',[]):
            exec(compile(''.join(c['source']),str(nb),'exec'),env)
    with np.load(RUNS/'exp40_expected_utility'/f'forest_f{f}.npz') as z:forest=dict(z)
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z:corr=dict(z)
    kernel,atlas=env['prepare_stimuli'](pix[ids],pix[u],True,forest,corr)
    entries=json.loads((root/'catalog.json').read_text())['blocks'];rows={}
    lookup={x.tobytes():i for i,x in enumerate(pix)}
    memo=ExactPairOCFMemo(RUNS/'exp50_reliable_time'/'pairs.npz');memo.path=HOME_RUN/'shuffle_check_pairs.npz'
    rng=np.random.default_rng(5000+f)
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in entries if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0] for s in [*sp.train_sessions,sp.heldout_session]]
        train=[x[ids,:3] for x in raw[:3]]
        old=[np.random.default_rng(3200+100*f+10*mi+j).permutation(340) for j in range(3)]
        a=[rng.permutation(340) for _ in range(3)];b=rng.permutation(2408);c=[rng.permutation(2408) for _ in range(3)]
        first,second,third=env['predict_recordings'](train,[x[u[o[p]]] for x,o,p in zip(raw,old,a)],raw[-1][ids[b]],
                  [x[ids[p],3:4] for x,p in zip(raw,c)],kernel,atlas,pix[u])
        out={'t1':np.concatenate([x[np.argsort(p)] for x,p in zip(first,a)]),'t2':second[np.argsort(b)],
             't3':np.concatenate([x[np.argsort(p)] for x,p in zip(third,c)])}
        for task,images in out.items():
            with np.load(RUNS/'exp32_release'/f'{task}_release_f{f}.npz') as z:
                original=z[f'pred{mi}'];truth=z[f'truth{mi}']
            difference=np.any(pix[original]!=images,axis=(1,2))
            delta=0.
            if difference.any():
                pred=[lookup[x.tobytes()] for x in images[difference]]
                p=eval_ocf_closed_bank(pred,truth[difference],pix,memo,n_workers=3)
                q=eval_ocf_closed_bank(original[difference],truth[difference],pix,memo,n_workers=3)
                delta=float(np.sum(p-q)/len(images))
            rows[f'{task}/{mouse}']=dict(total=len(images),different=int(difference.sum()),ocf_delta=delta)
    (HOME_RUN/f'order_check_f{f}.json').write_text(json.dumps(rows,indent=2))
    assert max(abs(r['ocf_delta']) for r in rows.values())<.05,rows
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:check(int(sys.argv[1]))
    else:
        for f in (2,3):
            if not launch(['scripts/exp50_shuffle_qa.py',str(f)],HOME_RUN/f'order_check_f{f}.log'):break
