"""Label-free 20-repeat Task 1 test with chance-adjusted agreement and coverage."""
import json
import numpy as np
from scripts.exp32_promoted import refine_unseen
from scripts.exp32_task1_agreement import temporal,estimates
from scripts.exp32_expected_ocf import posterior
from scripts.exp39_spatial_gaussian import make_kernel,rich_features,spatial_operators,SpatialEvidence
from scripts.exp40_portable import pair_utility_matrix
from scripts.supervise_exp32 import ROOT,RUNS
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def run():
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images']
    pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[0]
    ids=sp.seen_targets
    assert len(ids)==2408
    nb=json.loads((ROOT/'notebooks/exp32_latency_reconstruction.ipynb').read_text())
    import re,base64,zlib
    src=next(''.join(c['source']) for c in nb['cells'] if ''.join(c['source']).startswith('CAND_BITS ='))
    cand=np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(re.search(r"CAND_BITS = ['\"]([A-Za-z0-9+/=]+)",src)[1])),'B')).reshape(340,64,64)*255
    images=np.concatenate([pix,cand]).astype('f')/255
    unseen=np.arange(len(pix),len(images))
    k=make_kernel(rich_features(images),ids,unseen)
    ops=spatial_operators(images,ids,unseen,k)
    with np.load(RUNS/'exp40_expected_utility'/'forest_f0.npz') as z:
        util=pair_utility_matrix(cand,dict(z))
    results={}
    for mouse in ('mice1','mice2'):
        fit,trials,_=temporal(root,mouse,[*sp.train_sessions,sp.heldout_session],ids)
        rates,w,_=estimates(fit,k,None)
        model=SpatialEvidence(fit,k,ops)
        choices={'hard':[],'expected':[]}
        for positions in (np.arange(0,20,2),np.arange(1,20,2),np.arange(20)):
            q=[x[:,positions] for x in trials]
            aux=[model.score(x,i,w[i],True) for i,x in enumerate(q)]
            hard,ls=refine_unseen([x.sum(1) for x in q],rates,w,aux,len(positions),True)
            choices['hard'].append(np.stack(hard))
            choices['expected'].append(np.stack([np.argmax(posterior(x,.22)@util.T,axis=1) for x in ls]))
        results[mouse]={}
        for method,(a,b,full) in choices.items():
            agree=float(np.mean(a==b))
            chance=np.mean([np.bincount(i,minlength=340)@np.bincount(j,minlength=340)/(len(i)**2) for i,j in zip(a,b)])
            results[mouse][method]=dict(agreement=agree,chance=float(chance),adjusted=float((agree-chance)/(1-chance)),
                coverage=float(np.mean([len(np.unique(x))/340 for x in full])),n=int(a.size))
    (RUNS/'exp44_unseen_utility'/'split_half.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    run()
