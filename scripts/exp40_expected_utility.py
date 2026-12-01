"""Learn image-pair OCF utility from official training glyphs for Bayesian decisions."""
import argparse
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import read_recording,latency_features,prepare_stimuli
from scripts.exp32_radicals import patch_similarity
from scripts.exp35_residual_metric import view
from scripts.exp37_stroke_strength import calibrate
from scripts.supervise_exp32 import RUNS,ROOT
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


from scripts.exp40_visual_features import jaccard,pair_features


def utility(pix,ids,fold,directory,export=False):
    dest=directory/f'utility_f{fold}.npy'
    forest_file=directory/f'forest_f{fold}.npz'
    if dest.exists() and (not export or forest_file.exists()):
        return np.load(dest,mmap_mode='r')
    features=pair_features(pix[ids])
    # Source pred/target pairs predate all overnight experiments. Only seen
    # training-bank images may contribute utility labels on the current fold.
    with np.load(RUNS/'exp30_crossfit_noise'/'exact_pairs.npz') as z:
        gi,gj,value=[z[k] for k in ('i','j','v')]
    ix=np.full(len(pix),-1,dtype=int)
    ix[ids]=np.arange(len(ids))
    keep=(ix[gi]>=0)&(ix[gj]>=0)&(gi!=gj)
    i,j,y=ix[gi[keep]],ix[gj[keep]],value[keep]
    data=np.column_stack([f[i,j] for f in features])
    reserved=np.random.default_rng(40).choice(len(ids),size=len(ids)//8,replace=False)
    train=~np.isin(i,reserved)&~np.isin(j,reserved)
    test=np.isin(i,reserved)&np.isin(j,reserved)
    def fit(a,b):
        return HistGradientBoostingRegressor(loss='squared_error',max_iter=110,max_leaf_nodes=23,
                                              min_samples_leaf=45,l2_regularization=5.,random_state=40).fit(a,b)
    validation=fit(data[train],y[train]).predict(data[test])
    with np.load(ROOT/'.cache_tmp/hybrid_exact_ocf_2748.npz') as z:
        previous=z['S'][ids[i[test]],ids[j[test]]]
    quality=dict(training_pairs=int(train.sum()),held_pairs=int(test.sum()),
                 old_mae=float(np.mean(np.abs(previous-y[test]))),mae=float(np.mean(np.abs(validation-y[test]))),
                 old_spearman=float(spearmanr(previous,y[test]).statistic),spearman=float(spearmanr(validation,y[test]).statistic))
    (directory/f'surrogate_f{fold}.json').write_text(json.dumps(quality,indent=2))
    model=fit(data,y)
    from scripts.exp40_portable import export_forest,forest_prediction
    export_forest(model,forest_file)
    with np.load(forest_file) as saved:
        portable={k:saved[k] for k in saved.files}
    sample=data[::max(1,len(data)//4096)]
    np.testing.assert_allclose(model.predict(sample),forest_prediction(sample,portable),atol=1e-8,rtol=1e-7)
    if dest.exists():
        return np.load(dest,mmap_mode='r')
    matrix=np.empty((len(ids),len(ids)),dtype='f')
    for start in range(0,len(ids),32):
        sl=slice(start,start+32)
        block=np.column_stack([f[sl].ravel() for f in features])
        matrix[sl]=model.predict(block).reshape(matrix[sl].shape)
    np.fill_diagonal(matrix,100)
    np.save(dest,matrix)
    return matrix


def run(fold,tasks,arms):
    paths=load_paths()
    utility_root=RUNS/'exp40_expected_utility'
    out=RUNS/'exp40_fixed_t3' if arms==['fixed36'] else utility_root
    pics=np.load(paths.official/'train/pictures.npz')['images']
    pix=((pics>=128)*255).astype('B')
    sp=make_fold_splits(pics,seed=0)[fold]
    ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),3*len(ids))==(340,2408,7224)
    u=utility(pix,ids,fold,utility_root)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    entries=json.loads((paths.official/'catalog.json').read_text())['blocks']
    refroot=RUNS/'exp32_challenger'
    memo=ExactPairOCFMemo(RUNS/'exp32_closed'/'exact_pairs.npz')
    for src in ['exp32_confirm','exp32_state','exp32_refined','exp32_challenger']:
        p=RUNS/src/'exact_pairs.npz'
        if p.exists():
            memo._dict.update(ExactPairOCFMemo(p)._dict)
    if arms==['fixed36']:
        from zipfile import BadZipFile
        for src in ['exp40_expected_utility','exp41_decision_calibration']:
            try:
                memo._dict.update(ExactPairOCFMemo(RUNS/src/'exact_pairs.npz')._dict)
            except (EOFError,ValueError,OSError,BadZipFile):
                pass
    memo.path=out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    rows={(task,arm):[] for task in tasks for arm in arms}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(paths.official,next(e for e in entries if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,n)))[0][ids] for n in [*sp.train_sessions,sp.heldout_session]]
        train=[x[:,:3] for x in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit=[latency_features(x,p) for x,p in zip(train,profiles)]
        for task in tasks:
            temperature=calibrate(fit,kernel,task) if "calibrated" in arms else .2
            obs=[(None,latency_features(raw[-1],np.mean(profiles,axis=0)))] if task=='t2' else [
                 (i,latency_features(x[:,3:4],p)) for i,(x,p) in enumerate(zip(raw[:3],profiles))]
            predicted={k:[] for k in arms}
            for si,x in obs:
                logits=view(fit,x,kernel,si)[2]
                for arm in arms:
                    # The sharper arm isolates the decision utility. The calibrated
                    # arm accounts for uncertainty and the larger noisy trial pool.
                    temp={'sharp':.20,'calibrated':.7*temperature+.3*.20,'fixed36':.36}[arm]
                    probs=posterior(logits,temp)
                    decision=np.argmax(probs@u.T,axis=1)
                    predicted[arm].append(ids[decision])
            with np.load(refroot/f'{task}_latency_combo_f{fold}.npz') as z:
                ref=z[f'scores{mi}']
                truth=z[f'truth{mi}']
            for arm,pred in predicted.items():
                pred=np.concatenate(pred)
                scores=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=6)
                a=scores.reshape(-1,len(ids)).mean(0)
                b=ref.reshape(-1,len(ids)).mean(0)
                rows[task,arm].append((a,b))
                np.savez_compressed(out/f'{task}_{arm}_f{fold}_{mouse}.npz',pred=pred,truth=truth,scores=scores)
                print(fold,mouse,task,arm,round(float((a-b).mean()),3),flush=True)
    for (task,arm),pairs in rows.items():
        a,b=np.mean(np.asarray(pairs),axis=0)
        (out/f'{task}_{arm}_f{fold}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),
                                           **paired_sample_bootstrap_z(a,b,seed=40)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,required=True)
    p.add_argument('--tasks',nargs='+',required=True)
    p.add_argument('--arms',nargs='+',required=True)
    args=p.parse_args()
    run(args.fold,args.tasks,args.arms)
