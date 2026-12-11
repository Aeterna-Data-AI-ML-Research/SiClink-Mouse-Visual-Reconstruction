"""Task 3 ablation of sub-bin first-spike order, with frozen EXP70 predictions."""
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scripts.exp40_portable import corrected_utility
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths
from siclink.validation import make_fold_splits

PATHS = load_paths()
OUT = PATHS.runs / 't3_first_spike_order'
EXP70 = PATHS.runs / 'exp70_union_reranker'
C166 = PATHS.runs / 'exp166_t3_hungarian'
ALPHA = .20
PAIRS = 512
PRIOR_COUNT = 4
SEED = 19603
WINDOW = (900, 4800)  # samples at 30 kHz
MISSING = 32767
ARMS = ('shipped', 'first_spike_order', 'shuffled_gallery')


def onset_table(root, entry):
    with np.load(root / entry['path'], allow_pickle=True) as z:
        ptr, times, unit = (z[k] for k in ('trial_ptr', 'spike_samples', 'unit_index'))
        trial = np.repeat(np.arange(len(ptr)-1), np.diff(ptr))
        take = (times >= WINDOW[0]) & (times < WINDOW[1])
        first = np.full((len(ptr)-1,entry['n_units']), MISSING, np.int16)
        np.minimum.at(first, (trial[take], unit[take]), times[take].astype(np.int16))
        if entry['split'] == 'train':
            targets = z['target']
            order = np.lexsort((z['sample_ids'].astype(str), targets))
            assert np.array_equal(targets[order], np.repeat(np.arange(2748),4))
            return first[order].reshape(2748,4,-1)
        return first


def events(times,left,right):
    a,b=times[...,left],times[...,right]
    valid=(a!=MISSING)&(b!=MISSING)&(a!=b)
    return valid,(a<b)&valid


def select_pairs(train):
    left,right=np.triu_indices(train.shape[-1],1)
    reliability=np.empty(len(left))
    for start in range(0,len(left),192):
        sl=slice(start,start+192)
        valid,lead=events(train,left[sl],right[sl])
        freq=(lead.sum((0,1))+1)/(valid.sum((0,1))+2)
        # Missing pairs contribute zero. Cross-repeat products estimate
        # reproducibility of the direction after removing mean pair preference.
        residual=lead.astype('f')-valid*freq
        cross=(residual.sum(1)**2-(residual**2).sum(1)).sum(0)
        reliability[sl]=cross/np.maximum((residual**2).sum((0,1)),1)
    ids=np.argsort(-reliability,kind='stable')[:PAIRS]
    return left[ids],right[ids]


def order_evidence(train,query):
    left,right=select_pairs(train)
    valid,lead=events(train,left,right)
    rate=(lead.sum((0,1))+1)/(valid.sum((0,1))+2)
    prob=(lead.sum(1)+PRIOR_COUNT*rate)/(valid.sum(1)+PRIOR_COUNT)
    ok,on=events(query,left,right)
    # Conditional order only: neither non-firing units nor tied units cast a vote.
    ll=on.astype('f')@np.log(prob/rate).astype('f').T
    ll+=(ok&~on).astype('f')@np.log((1-prob)/(1-rate)).astype('f').T
    ll-=ll.mean(1,keepdims=True)
    term=ll/np.maximum(ll.std(1,keepdims=True),1e-6)
    assert np.isfinite(term).all()
    return term, float(ok.sum(1).mean())


def smoke():
    demo=PATHS.demo
    entry=next(e for e in json.loads((demo/'catalog.json').read_text())['blocks'] if e.get('task')=='task1')
    x=onset_table(demo,entry)[:20].reshape(5,4,-1)
    train,q=x[:,:3],x[:,3]
    a,_=order_evidence(train,q)
    b,_=order_evidence(train,q[::-1])
    assert a.shape==(5,5)
    np.testing.assert_allclose(a[::-1],b,atol=1e-5)
    assert np.all(order_evidence(train,np.full_like(q,MISSING))[0]==0)


def evaluate_mouse(f,mouse,sp,ids,pix,utility,entries,memo):
    checkpoint=OUT/f'f{f}_{mouse}.npz'
    if checkpoint.exists():
        with np.load(checkpoint) as z: return dict(z)
    with np.load(C166/'cache'/f'revised_f{f}_{mouse}.npz') as z: posterior=z['revised']
    with np.load(EXP70/f'f{f}_{mouse}.npz') as z: old,old_scores=z['pred'],z['score']
    n=len(ids)
    assert posterior.shape==(3,2408,2408) and len(old)==len(old_scores)==7224
    picks={arm:[] for arm in ARMS}
    active=[]
    for j,day in enumerate(sp.train_sessions):
        e=next(e for e in entries if e['split']=='train' and e['mouse']==mouse and e['session']==day)
        raw=onset_table(PATHS.official,e)[ids]
        rng=np.random.default_rng(SEED+100*f+10*int(mouse[-1])+j)
        perm=rng.permutation(n)
        term,coverage=order_evidence(raw[:,:3],raw[perm,3])
        active.append(coverage)
        probabilities=posterior[j][perm]
        shipped=ids[(probabilities@utility.T).argmax(1)][np.argsort(perm)]
        np.testing.assert_array_equal(shipped,old.reshape(3,n)[j])
        picks['shipped'].append(shipped)
        logp=np.log(np.maximum(probabilities.astype('d'),1e-30))
        for arm,zterm in [('first_spike_order',term),('shuffled_gallery',term[:,rng.permutation(n)])]:
            updated=softmax(logp+ALPHA*zterm,axis=1)
            picks[arm].append(ids[(updated@utility.T).argmax(1)][np.argsort(perm)])
    truth=np.tile(ids,3)
    record=dict(truth=truth,mean_observed_pairs=np.array(active))
    for arm in ARMS:
        pred=np.concatenate(picks[arm])
        vals=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=4)
        assert vals.shape==(7224,) and np.isfinite(vals).all()
        if arm=='shipped': np.testing.assert_allclose(vals,old_scores,rtol=0,atol=1e-4)
        record['pred_'+arm],record['score_'+arm]=pred,vals
    tmp=checkpoint.with_suffix('.partial.npz')
    np.savez_compressed(tmp,**record)
    tmp.replace(checkpoint)
    return record


def summarize(records,arm):
    def combine(name):
        return np.stack([r[name] for r in records])
    scores,base=combine('score_'+arm),combine('score_shipped')
    clustered=lambda a:a.reshape(-1,2408).mean(0,dtype=np.float64)
    return dict(ocf=float(scores.mean(dtype=np.float64)),per_mouse=scores.mean(1,dtype=np.float64).tolist(),
                exact_id=float((combine('pred_'+arm)==combine('truth')).mean()),
                changed=int((combine('pred_'+arm)!=combine('pred_shipped')).sum()),
                paired=paired_sample_bootstrap_z(clustered(scores),clustered(base),seed=SEED))


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    smoke()
    OUT.mkdir(exist_ok=True,parents=True)
    report=dict(alpha=ALPHA,pairs=PAIRS,prior_count=PRIOR_COUNT,seed=SEED,window_ms=[30,160],
                protocol='Fixed settings across folds. First three repeats fit session-specific pairs and conditional ordering probabilities. Held-out fourth repeat. Same exp70 posterior and corrected utility for all arms. Control permutes gallery labels. Bootstrap clusters rows by glyph over both mice and all three sessions.',
                demo_smoke='Real demo spike times; numerical and row-order checks only.',folds={})
    data=PATHS.official
    imgs=np.load(data/'train/pictures.npz')['images']
    pix=(imgs>=128).astype('B')*255
    entries=json.loads((data/'catalog.json').read_text())['blocks']
    splits=make_fold_splits(imgs,seed=0)
    for f in (0,1):
        sp=splits[f];ids=sp.seen_targets
        assert len(np.unique(ids))==2408 and len(sp.train_sessions)==3
        u=np.load(PATHS.runs/'exp40_expected_utility'/f'utility_f{f}.npy')
        with np.load(PATHS.runs/'exp43_matrix_completion'/f'correction_f{f}.npz') as z: utility=corrected_utility(u,dict(z))
        path=OUT/f'pairs_f{f}.npz'
        memo=ExactPairOCFMemo(path if path.exists() else C166/f'pairs_f{f}.npz')
        memo.path=path
        records=[]
        for mouse in ('mice1','mice2'):
            r=evaluate_mouse(f,mouse,sp,ids,pix,utility,entries,memo)
            records.append(r)
            print('finished',f,mouse,{a:float(r['score_'+a].mean()) for a in ARMS},flush=True)
        report['folds'][str(f)]={a:summarize(records,a) for a in ARMS}
        report['folds'][str(f)]['n']=sum(len(r['truth']) for r in records)
        (OUT/'REPORT.json').write_text(json.dumps(report,indent=2))
    report['promotion_gate_pass']=all(f['first_spike_order']['paired']['delta_mean']>=.30 and f['first_spike_order']['paired']['z']>=2.5 and f['first_spike_order']['ocf']>f['shuffled_gallery']['ocf'] for f in report['folds'].values())
    (OUT/'REPORT.json').write_text(json.dumps(report,indent=2))
    print('gate',report['promotion_gate_pass'],flush=True)


if __name__=='__main__':
    main()
