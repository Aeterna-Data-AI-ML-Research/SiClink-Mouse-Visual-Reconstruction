"""PNG-parity validation with candidate images rendered by the exact published font code."""
import hashlib
import json
import sys
import numpy as np
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import read_recording,refine_unseen,latency_features
from scripts.exp32_task1_agreement import estimates
from scripts.exp39_spatial_gaussian import make_kernel,rich_features,spatial_operators,SpatialEvidence
from scripts.exp40_portable import pair_utility_matrix
from scripts.exp40_transfer import counts
from scripts.exp56_render_transfer import OUT,sources
from scripts.supervise_exp32 import RUNS,launch,wait_path
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths

def run(f,version):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    groups=sources(img);u=groups[f-4];ids=np.setdiff1d(np.arange(len(img)),u)
    assert (len(u),len(ids))==(340,2408)
    with np.load(OUT/'rendered.npz') as z:
        assert np.array_equal(z['ids'],np.concatenate(groups))
        rend=z[version][(f-4)*340:(f-3)*340]
    bank=np.concatenate([pix,rend]);unknown=np.arange(len(pix),len(bank))
    xy=bank.astype('f')/255
    kernel=make_kernel(rich_features(xy),ids,unknown)
    ops=spatial_operators(xy,ids,unknown,kernel)
    with np.load(RUNS/'exp44_unseen_utility'/f'forest_f{f}.npz') as z: util=pair_utility_matrix(rend,dict(z))
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    fingerprint=hashlib.sha256(rend.tobytes()).hexdigest()[:12]
    memo=ExactPairOCFMemo(OUT/f'pairs_{f}_{fingerprint}.npz')
    # Deliberately use separate ids for prediction render and truth even on a correct pick.
    perfect=eval_ocf_closed_bank(unknown,u,bank,memo,n_workers=6)
    comparisons=[];alt=[];acc=[]
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,f'session{d}')))[0] for d in range(1,5)]
        tr=[x[ids] for x in raw];profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in tr]
        ords=[np.random.default_rng(3200+100*f+10*mi+i).permutation(340) for i in range(4)]
        truth=u[ords];queries=[x[t] for x,t in zip(raw,truth)]
        fit=[latency_features(x,p) for x,p in zip(tr,profiles)];old=[counts(x) for x in tr]
        q=[latency_features(x,p) for x,p in zip(queries,profiles)];oq=[counts(x) for x in queries]
        r,w,_=estimates(fit,kernel,None);br,bw,_=estimates(old,kernel,None)
        model=SpatialEvidence(fit,kernel,ops)
        aux=[model.score(x,i,w[i],True) for i,x in enumerate(q)]
        _,ls=refine_unseen([x.sum(1) for x in q],r,w,aux,4,True)
        chosen=np.concatenate([np.argmax(posterior(x,.22)@util.T,axis=1) for x in ls])
        control=np.concatenate(refine_unseen([x.sum(1) for x in oq],br,bw,[np.zeros_like(x) for x in aux],4))
        pred=eval_ocf_closed_bank(unknown[chosen],truth.ravel(),bank,memo,n_workers=6)
        base=eval_ocf_closed_bank(unknown[control],truth.ravel(),bank,memo,n_workers=6)
        score=[np.take_along_axis(a.reshape(4,340),np.argsort(truth,axis=1),axis=1).mean(0) for a in (pred,base)]
        comparisons.append(score);acc.append(float(np.mean(u[chosen]==truth.ravel())))
        if version=='alternative':
            with np.load(OUT/f'published_f{f}_{mouse}.npz') as z:alt.append((score[0],z['scores']))
        np.savez_compressed(OUT/f'{version}_f{f}_{mouse}.npz',scores=score[0],base=score[1],truth=truth.ravel(),pred=chosen)
    a,b=np.mean(comparisons,axis=0)
    report=dict(ocf=float(a.mean()),reference=float(b.mean()),correct_render_ocf=float(perfect.mean()),identity_accuracy=acc,
                **paired_sample_bootstrap_z(a,b,seed=56))
    if alt:
        a,b=np.mean(alt,axis=0);report['vs_published_render']=paired_sample_bootstrap_z(a,b,seed=56)
    (OUT/f'{version}_f{f}.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]),sys.argv[2])
    elif wait_path(OUT/'mapping_quality.json'):
        quality=json.loads((OUT/'mapping_quality.json').read_text())
        if quality.get('identity_check_passed'):
            with np.load(OUT/'rendered.npz') as z:distinct=not np.array_equal(z['published'],z['alternative'])
            tasks=[(f,v) for v in (['published','alternative'] if distinct else ['published']) for f in (4,5)]
            for f,v in tasks:
                if not launch(['scripts/exp56_render_eval.py',str(f),v],OUT/f'{v}_f{f}.log'):break
            else:(OUT/'finished').touch()
