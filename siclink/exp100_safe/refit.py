"""Local four-session T2_1 refit. Save each fitted component and mouse's decoded IDs."""
import ast
import base64
import gc
import json
import zlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence
from scripts.exp32_radicals import RadicalAtlas
from scripts.exp50_temporal_filters import time_bank
from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import glyph_features, sqdist
from siclink.exp95_s1.hooks import S1Hooks, build_locked_logits_s1, split_half_reliability, unit_w_dead
from siclink.paths import ALLOW_KAGGLE_SUBMIT

def definitions(path, names):
    tree=ast.parse(Path(path).read_text())
    nodes=[n for n in tree.body if getattr(n,'name',None) in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),path,'exec'),globals())

definitions('scripts/run_exp32_overnight.py',['rich_features','make_kernel'])
definitions('scripts/exp32_promoted.py',['prepare_stimuli','read_recording'])
definitions('scripts/exp76_match.py',['Matcher','train_matcher','embed'])
definitions('siclink/exp97_guns/part_b.py',['neural_features'])
root=Path('data/official_dataset')
cache=Path('.cache_tmp/exp100_safe')
assert ALLOW_KAGGLE_SUBMIT is False
torch.set_num_threads(4)
torch.set_default_device('cpu')
torch.set_num_interop_threads(1)
pics=((np.load(root/'train/pictures.npz')['images']>=128)*255).astype('B')
cand=np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(Path('siclink/exp28_krr_assign/data/CAND_BITS.b64').read_text())),dtype='B')).reshape(340,64,64)*255
entries=json.loads((root/'catalog.json').read_text())['blocks']
U=np.load('runs/exp40_expected_utility/utility_ffull.npy',mmap_mode='r')
assert U.shape==(2748,2748)
kernel=None
for mi,mouse in enumerate(('mice1','mice2')):
    out=cache/f't2_{mouse}.npz'
    if out.exists(): continue
    src=sorted([e for e in entries if e['split']=='train' and e['mouse']==mouse],key=lambda b:b['session'])
    assert [e['session'] for e in src]==[f'session{i}' for i in range(1,5)]
    target=next(b for b in entries if b.get('task')=='task2' and b['mouse']==mouse and b['session']=='session5')
    x,ids=read_recording(root,target)
    train=[read_recording(root,b)[0] for b in src]
    assert all(v.shape[:2]==(2748,4) for v in [*train,x])
    uw=unit_w_dead(split_half_reliability(x),.25)
    lp=cache/f't2_{mouse}_locked.npy'
    if not lp.exists():
        if kernel is None:
            kernel,atlas=prepare_stimuli(pics,cand)
            del atlas
        profiles=[]; fit=[]; days=[]
        for v in train:
            weighted=v*uw[None,None,:,None]
            p=weighted.reshape(-1,*v.shape[-2:]).mean(0)
            a,b=time_bank(weighted,p)
            profiles.append(p);fit.append(a);days.append(b)
            del weighted
        q,y=time_bank(x*uw[None,None,:,None],np.mean(profiles,0))
        ll=build_locked_logits_s1(fit,days,q,y,kernel,S1Hooks(beta_target_within=(0,.15)[mi],gamma_krr=.96))
        np.save(lp,ll)
        del fit,days,q,y,a,b
    print(mouse,'locked evidence ready',flush=True)
    xs=[neural_features(v,uw) for v in train]
    del train
    path=cache/f't2_{mouse}_matcher.pt'
    if path.exists():
        net=Matcher([v.shape[-1] for v in xs])
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        net.eval()
    else:
        net,_=train_matcher(xs,pics,760+mi)
        torch.save(net.state_dict(),path)
    assert all(p.device.type=='cpu' for p in net.parameters())
    def embed_day(v):
        return embed(net,v,v.mean((0,1)),np.maximum(v.std((0,1)),.12))
    gallery=np.mean([embed_day(v) for v in xs],0)
    gallery/=np.maximum(np.linalg.norm(gallery,axis=1,keepdims=True),1e-7)
    query=embed_day(neural_features(x,uw))
    ll=add_evidence(np.load(lp),query@gallery.T,.15).astype('f')
    pred=(posterior(ll,.17)@U.T).argmax(1)
    np.savez(out,ids=ids.astype(str),idx=pred,uw=uw,training_seed=760+mi)
    print(mouse,'unique',len(np.unique(pred)),flush=True)
    del ll,x,xs
    gc.collect()

