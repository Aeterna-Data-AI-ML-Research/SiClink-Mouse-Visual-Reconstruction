"""Measure complete directed OCF rows for a small panel of broadly useful outputs."""
import json
import multiprocessing as mp
import sys
import numpy as np
from scipy.special import softmax
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import prepare_stimuli,read_recording,latency_features
from scripts.exp35_residual_metric import view
from scripts.exp40_portable import corrected_utility
from scripts.supervise_exp32 import RUNS,launch
from siclink.metrics import eval_ocf_uint8
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp51_exact_outputs'
def panel(matrix):
    # Choose from images alone. Equal prior, then soft distributions conditioned
    # on individual shapes give broad and specialized plausible output glyphs.
    prior=matrix.mean(1)
    chosen=list(np.argsort(prior)[-6:])
    y=matrix.copy()
    np.fill_diagonal(y,55)
    y-=y.mean(1,keepdims=True)
    y/=np.maximum(y.std(1,keepdims=True),.01)
    votes=np.zeros(len(y))
    for temp in (1.5,2.5):
        smoothed=softmax(y/temp,axis=1)@matrix.T
        winners=np.argpartition(smoothed,-3,axis=1)[:,-3:]
        votes+=np.bincount(winners.ravel(),minlength=len(y))
    votes[chosen]=-1
    return np.array(chosen+list(np.argsort(votes)[-6:]))
def worker_init():
    global PIX
    PIX=((np.load(load_paths().official/'train/pictures.npz')['images']>=128)*255).astype('B')
def batch_score(pair):
    i,js=pair
    return js,eval_ocf_uint8(PIX[np.full(len(js),i)],PIX[js],device='cpu',batch_size=8)
def exact_rows(matrix,ids):
    rows=panel(matrix)
    result=[]
    # Cache availability only accelerates a preselected full row of 2,748 directed pairs.
    memo=ExactPairOCFMemo(RUNS/'exp43_matrix_completion'/'exact_pairs.npz')
    memo._dict.update(ExactPairOCFMemo(RUNS/'exp45_targeted_exact'/'pairs.npz')._dict)
    with mp.get_context('spawn').Pool(6,initializer=worker_init) as pool:
        for i in ids[rows]:
            path=OUT/f'row_{i}.npy'
            if not path.exists():
                vals=np.array([memo.get(i,j) if memo.get(i,j) is not None else np.nan for j in range(2748)],dtype='f')
                vals[i]=100
                missing=np.flatnonzero(~np.isfinite(vals))
                for js,scores in pool.imap_unordered(batch_score,[(int(i),missing[a:a+16]) for a in range(0,len(missing),16)]):
                    vals[js]=scores
                assert np.isfinite(vals).all()
                np.save(path,vals)
                print(int(i),len(missing),flush=True)
            result.append(np.load(path)[ids])
    return rows,np.stack(result)
def run(f):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),len(ids)*3)==(340,2408,7224)
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z: matrix=corrected_utility(u,dict(z))
    ix,exact=exact_rows(matrix,ids)
    delta=exact-matrix[ix]
    np.savez_compressed(OUT/f'panel_f{f}.npz',index=ix,exact=exact)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp43_matrix_completion'/'exact_pairs.npz')
    memo.path=OUT/'pairs.npz'
    if memo.path.exists():memo.load()
    rows=[]
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        train=[a[:,:3] for a in raw]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit=[latency_features(x,p) for x,p in zip(train,profiles)]
        chosen=[];control=[]
        for j,(x,p) in enumerate(zip(raw,profiles)):
            probs=posterior(view(fit,latency_features(x[:,3:4],p),kernel,j)[2],.36)
            reward=probs@matrix.T
            control.extend(ids[np.argmax(reward,axis=1)])
            reward[:,ix]+=probs@delta.T
            chosen.extend(ids[np.argmax(reward,axis=1)])
        with np.load(RUNS/'exp43_matrix_completion'/f't3_factor_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(control,z['pred']);truth=z['truth'];base=z['scores']
        vals=eval_ocf_closed_bank(chosen,truth,pix,memo,n_workers=4)
        rows.append((vals.reshape(-1,len(ids)).mean(0),base.reshape(-1,len(ids)).mean(0)))
        np.savez_compressed(OUT/f't3_f{f}_{mouse}.npz',scores=vals,truth=truth,pred=chosen)
    a,b=np.mean(rows,axis=0)
    (OUT/f't3_f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=51)),indent=2))
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)>1:run(int(sys.argv[1]))
    else:
        (OUT/'NOTES.md').write_text('Select twelve output glyphs using only source-bank image scores, before viewing neural predictions or cache availability. Six maximize the global mean score and another six frequently rank highly under shape-conditioned priors. Compute every selected directed row with the official CPU OCF and memoize. Only source/source entries participate in decoding. Compare with the promoted rank-eight Task 3 model on full folds. Advance on +0.25 both discovery folds.\n')
        for f in range(4):
            if not launch(['scripts/exp51_exact_outputs.py',str(f)],OUT/f'f{f}.log'):break
            if f==1 and min(json.loads((OUT/f't3_f{i}.json').read_text())['delta_mean'] for i in (0,1))<.25:
                (OUT/'finished').touch();break
        else:(OUT/'finished').touch()
