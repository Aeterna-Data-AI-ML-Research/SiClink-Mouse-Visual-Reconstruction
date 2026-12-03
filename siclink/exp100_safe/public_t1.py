"""Rebuild verified n=2748 public logits using only the exp85 CPU bag."""
import json,sys
from pathlib import Path
import numpy as np
from src.ocf.score import score
from siclink.exp99_t1_cal import audit
sys.path[:]=[p for p in sys.path if '/sources/' not in p]
from siclink.exp99_t1_cal import public
from siclink.paths import ALLOW_KAGGLE_SUBMIT
assert ALLOW_KAGGLE_SUBMIT is False
cache=public.CACHE=Path('.cache_tmp/exp100_safe')
with np.load(public.BAG/'public_L79_R20.npz',allow_pickle=True) as bank:
    stored={k:bank[k] for k in ('logits','util','msi')}
    ids=bank['sample_ids'].astype(str)
lfpath=cache/'t1_full_logits.npy'
if not lfpath.exists(): np.save(lfpath,public.fused_logits(public.averaged_rates(),stored)[2])
lf=np.load(lfpath)
base=np.stack([(audit.posterior(x,.22)@stored['util'].T).argmax(1) for x in lf])
new=np.stack([(audit.posterior(x,(.16,.12)[int(m)])@stored['util'].T).argmax(1) for x,(m,s) in zip(lf,stored['msi'])])
indices=np.load(public.BAG/'public_R20_choices.npz')['exp79_base'].reshape(8,340)
assert [len(np.unique(b)) for b in base.reshape(2,-1)]==[336,315]
assert ((base!=indices).reshape(2,-1).sum(1)==[193,92]).all()
assert ((base!=new).reshape(2,-1).sum(1)==[76,300]).all()
codes=np.load(public.BAG/'public_bundle_meta.npz')['codes']
np.savez(cache/'t1.npz',ids=ids,idx=new,old=base,pix=audit.hi_res(codes))
print('Task 1 parity checks passed')

