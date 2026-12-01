"""Expand possible outputs with fixed glyph parts selected by source-only visual clusters."""
import json
import sys
import numpy as np
from sklearn.cluster import KMeans
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence
from scripts.exp32_promoted import prepare_stimuli,read_recording
from scripts.exp35_residual_metric import view
from scripts.exp40_portable import corrected_utility,forest_prediction
from scripts.exp40_visual_features import pair_features
from scripts.exp50_temporal_filters import time_bank,time_components,score_time
from scripts.supervise_exp32 import RUNS,launch
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp54_new_actions'
def action_bank(known):
    low=known.astype('f').reshape(-1,8,8,8,8).mean((2,4))/255
    flat=low.reshape(len(known),-1)
    train=(flat-flat.mean(0))/np.maximum(flat.std(0),.10)
    labels=KMeans(48,n_init=5,random_state=54).fit_predict(train)
    actions=[];donors=[]
    present={x.tobytes() for x in known}
    for group in np.unique(labels):
        ix=np.flatnonzero(labels==group)
        center=low[ix].mean(0)
        for axis in (0,1):
            tiles=low[ix] if axis==0 else low[ix].transpose(0,2,1)
            target=center if axis==0 else center.T
            # Independently prefer dense examples near the local cluster prototype.
            selected=[]
            for sl in (slice(None,4),slice(4,None)):
                error=np.mean((tiles[:,sl]-target[sl])**2,axis=(1,2))
                selected.append(ix[np.argmin(error)])
            a,b=known[selected]
            if axis: a,b=a.T,b.T
            seam=min(range(27,38),key=lambda k:np.count_nonzero(a[k-1]!=b[k])+.15*np.count_nonzero(a[k-1]|b[k]))
            joined=np.concatenate([a[:seam],b[seam:]])
            if axis:joined=joined.T
            key=joined.tobytes()
            if key in present:continue
            present.add(key);actions.append(joined);donors.append(selected)
    return np.asarray(actions),np.asarray(donors)
def run(f,margins):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),len(ids)*3)==(340,2408,7224)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z: corr=dict(z)
    matrix=corrected_utility(u,corr)
    synth,parents=action_bank(pix[ids])
    pairs=pair_features(np.concatenate([pix[ids],synth]))
    with np.load(RUNS/'exp40_expected_utility'/f'forest_f{f}.npz') as z: forest=dict(z)
    n=len(ids);extra=[]
    for i,(a,b) in enumerate(parents):
        x=np.column_stack([g[n+i,:n] for g in pairs])
        offset=.5*(corr['bi'][a]+corr['bi'][b])+corr['bj']
        factors=.5*(corr['left'][a]+corr['left'][b])@corr['right'].T
        extra.append(forest_prediction(x,forest)+offset+np.clip(factors,-6,6))
    extra=np.asarray(extra,dtype='f')
    del pairs
    imagebank=np.concatenate([pix,synth])
    np.savez_compressed(OUT/f'actions_f{f}.npz',images=synth,donors=ids[parents])
    memo=ExactPairOCFMemo(RUNS/'exp50_reliable_time'/'pairs.npz')
    memo.path=OUT/f'pairs_f{f}.npz'
    if memo.path.exists():memo.load()
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    rows={m:[] for m in margins};rates={m:[] for m in margins}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        train=[a[:,:3] for a in raw]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        pairs=[time_bank(x,p) for x,p in zip(train,profiles)]
        aligned=[a for a,b in pairs];days=[b for a,b in pairs]
        filt=time_components(days,'t3')
        chosen={m:[] for m in margins};control=[]
        for j,(x,p) in enumerate(zip(raw,profiles)):
            q,y=time_bank(x[:,3:4],p)
            logit=add_evidence(view(aligned,q,kernel,j)[2],score_time(days,filt,y,kernel,j),.35)
            probs=posterior(logit,.36)
            base=probs@matrix.T;hyp=probs@extra.T
            orig=ids[base.argmax(1)];control.extend(orig)
            for m in margins:
                new=np.where(hyp.max(1)>base.max(1)+m,len(pix)+hyp.argmax(1),orig)
                chosen[m].extend(new)
        with np.load(RUNS/'exp50_reliable_time'/f't3_0.35_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(control,z['pred']);truth=z['truth'];reference=z['scores']
        for m,pred in chosen.items():
            scores=eval_ocf_closed_bank(pred,truth,imagebank,memo,n_workers=4)
            rows[m].append((scores.reshape(-1,n).mean(0),reference.reshape(-1,n).mean(0)))
            rates[m].append(float(np.mean(np.asarray(pred)>=len(pix))))
            np.savez_compressed(OUT/f't3_{m:.2f}_f{f}_{mouse}.npz',scores=scores,pred=pred,truth=truth)
    for m,pair in rows.items():
        a,b=np.mean(pair,axis=0)
        (OUT/f't3_{m:.2f}_f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),use=rates[m],
            **paired_sample_bootstrap_z(a,b,seed=54)),indent=2))
def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'NOTES.md').write_text('Form up to 96 novel output glyphs from 48 source-only visual clusters. Each donor half approximates the cluster mean; a low-discontinuity seam joins them. The frozen image-pair forest and interpolated donor residuals estimate score against every known truth. Permit a new image if its expected OCF exceeds the existing action by 0.5 or 1.25. Full exact visual scoring, two mice and full folds. Qualify on +0.30 both discovery folds, verify both reserves. The archived notebook remains the reference.\n')
    margins=[.5,1.25]
    for f in range(4):
        if not launch(['scripts/exp54_new_actions.py',str(f),*map(str,margins)],OUT/f'f{f}.log'):return
        if f==1:
            gains={m:min(json.loads((OUT/f't3_{m:.2f}_f{i}.json').read_text())['delta_mean'] for i in (0,1)) for m in margins}
            best=max(gains,key=gains.get)
            if gains[best]<.30:break
            margins=[best]
    (OUT/'finished').touch()
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]),list(map(float,sys.argv[2:])))
    else:main()
