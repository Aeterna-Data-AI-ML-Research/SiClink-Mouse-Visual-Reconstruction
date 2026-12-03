"""Cross-fold evaluation of confidence-gated cross-session L84 evidence."""
import sys,json
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import linear_sum_assignment
from src.ocf.score import score
from siclink.exp99_t1_cal import audit as T
sys.path[:]=[p for p in sys.path if '/sources/' not in p]
from siclink.paths import ALLOW_KAGGLE_SUBMIT
assert ALLOW_KAGGLE_SUBMIT is False
cp=ThreadPoolExecutor(max_workers=4)
cache=Path('.cache_tmp/exp100_safe')
out=Path('runs/exp100_safe_floor/REPORT_t1_confidence_gate.json')
from itertools import product
idx=np.arange(340)
seeds=(99084,99184)
taus=(.16,.12)
bm=(0,.25,.5,.75,1.)
tm=(.10,.25,.50)
ref=json.loads((T.RUNS/'exp85_v4_audit/stage1/REPORT_stage1.json').read_text())
alpha=[ref['selects']['iso'][m]['alpha'] for m in T.MICE]
root=T.ROOT/'data/official_dataset'
catalog=json.loads((root/'catalog.json').read_text())['blocks']
def mouse_cells(scores):
    return {"m1": float(scores[0].mean()), "m2": float(scores[1].mean()), "mean": float(scores.mean())}

def derange(rng):
    while True:
        p=rng.permutation(340)
        if np.all(p!=idx): return p
def fuse(x,y,m):
    x=x.astype('d')
    mix=((1-alpha[m])*x+alpha[m]*y.astype('d')).astype('f').astype('d')
    return (mix*(x.std()/(mix.std()+1e-6))).astype('f')
def setup(f):
    with np.load(T.READ/f'exp84_v3/cache_decode_f{f}.npz') as z:
        base,truth,msi,unseen=(z[k] for k in ('logits','truth','msi','unseen'))
    assert np.array_equal(msi,[(m,s) for m in range(2) for s in range(4)])
    raw=np.load(T.READ/f'exp85_stage1/L84_f{f}_cpu.npy')
    ratio=np.mean([T.centered(x).std() for x in base])/np.mean([T.centered(x).std() for x in raw])
    raw=(raw.astype('d')*ratio).astype('f')
    rng=np.random.default_rng(seeds[f-4])
    ps=[derange(rng) for _ in range(8)]
    native=[fuse(x,y,i//4) for i,(x,y) in enumerate(zip(base,raw))]
    local=lambda values:np.array([x[p] for x,p in zip(values,ps)]).reshape(2,4,340,-1)
    L=local(native); twins=local(raw); bs=local(base)
    with np.load(T.RUNS/'exp56_render_transfer/rendered.npz') as z: published=z['published'].reshape(2,340,64,64)[f-4]
    with np.load(T.RUNS/f'exp44_unseen_utility/forest_f{f}.npz') as z: U=T.pair_utility_matrix(published,dict(z))
    pics=np.load(root/'train/pictures.npz')['images']
    codes=np.load(T.RUNS/'exp56_render_transfer/mapping.npz')['code'][unseen]
    gt=pics[unseen]
    # Canonical row identities used only at data ingestion (raw block reconstruction) and evaluation.
    labels=np.stack([truth[i,p] for i,p in enumerate(ps)]).reshape(2,4,340)
    P=np.array([[T.posterior(x,taus[m]) for x in L[m]] for m in (0,1)])
    matches=np.array([[linear_sum_assignment(np.log(P[m,s]@P[m,s+1].T+1e-9),maximize=True)[1] for s in (0,2)] for m in (0,1)])
    return dict(L=L,tw=twins,base=bs,labels=labels,U=U,pix=T.hi_res(codes),gt=gt,P=P,match=matches,unseen=unseen,published=published,pics=pics,
                memo=np.load(cache/f'gate_memo{f}.npy') if (cache/f'gate_memo{f}.npy').exists() else np.full((340,340),np.nan))
def evaluate(d,m,ls):
    result={}
    for reg,anchors in [('R4',(0,1,2,3)),('A_R8',(0,2))]:
        picks=[]
        for i,s in enumerate(anchors):
            x=ls[s] if reg=='R4' else (ls[s]+ls[s+1][d['match'][m,i]])*.5
            c=(T.posterior(x,taus[m])@d['U'].T).argmax(1)
            picks.append(c[np.argsort(d['labels'][m,s])])
        result[reg]=T.exact(picks,idx,d['pix'],d['gt'],d['memo'],cp).mean(0)
    return result
D={f:setup(f) for f in (4,5)}
assert not set(D[4]['unseen'])&set(D[5]['unseen'])
grid={f:{} for f in D}
def score_grid(f,key,m,ls):
    res=evaluate(D[f],m,ls)
    for r,vec in res.items():
        grid[f].setdefault(key,{}).setdefault(r,{})[m]=vec
def vec(f,key,r):
    return np.stack([grid[f][key][r][m] for m in (0,1)])
def transport(a,b,t):
    k=np.log((a@b.T).astype('d')+1e-9)/t
    k=np.exp(k-k.max(1,keepdims=True))
    v=np.ones(340)
    for _ in range(80):
        u=1/(k@v); v=1/(k.T@u); v/=v.mean()
    M=k*v
    return (M/M.sum(1,keepdims=True)).astype('f')
previous=json.loads(Path('runs/exp99_t1_cal/REPORT_t1_xsess_l84.json').read_text())
for f,d in D.items():
    for m in (0,1): score_grid(f,'base',m,d['L'][m])
    for r in ('R4','A_R8'):
        expected=previous['results'][r]['A'][str(f)]['locked']
        np.testing.assert_allclose(vec(f,'base',r).mean(1),[expected['m1'],expected['m2']],rtol=0,atol=1e-5)
    np.save(cache/f'gate_memo{f}.npy',d['memo'])
    print('matched baseline',f,flush=True)

# Absolute peak and reciprocity reflect whether a donor query is uniquely identified.
# Confidence is max forward transport probability for a mutual top-1 match, zero otherwise.
def signals(d,m,donor,cols,t):
    products, conf=[],[]
    for s in range(4):
        vals=[]; peaks=[]
        for j in range(4):
            if s==j: continue
            transport_matrix=transport(d['P'][m,s],donor['P'][m,j][:,cols[j]],t)
            best=transport_matrix.argmax(1)
            mutual=(transport_matrix.argmax(0)[best]==idx)
            vals.append(transport_matrix@donor['tw'][m,j][:,cols[j]])
            peaks.append(transport_matrix[idx,best]*mutual)
        products.append(vals);conf.append(peaks)
    return np.stack(products),np.stack(conf)
def gated(d,m,sig,b,p):
    vals,conf=sig
    keep=conf>=p
    # Keep denominator of three so rejected matches do not amplify the remaining ones.
    return d['L'][m]+b*(vals*keep[:,:,:,None]).mean(1),float(keep.mean())
opts=['base']+list(product((.25,.5,.75,1.),(.25,.5),(.35,.65,.9)))
rates={}; reports={'folds':{},'grid':{},'settings':{'gate':'mutual top-1 and absolute transport peak >= threshold; divisor fixed at three','tuned':'beta, match temperature and confidence threshold; shared by mice; tune each regime on opposite fold','regimes':'R4 and A_R8 with baseline Hungarian pair matching frozen before decoding; independent session derangements','negative':'opposite disjoint glyph block plus independent donor-column permutations, seeds 92751+10*fold+mouse_index','temperatures':[.16,.12],'ALLOW_KAGGLE_SUBMIT':False}}
for f,d in D.items():
    for m in (0,1):
        for t in (.25,.5):
            sig=signals(d,m,d,[idx]*4,t)
            for b,_,p in (k for k in opts[1:] if k[1]==t):
                k=(b,t,p); ls,accept=gated(d,m,sig,b,p)
                rates[f,m,k]=accept
                score_grid(f,k,m,ls)
            np.save(cache/f'gate_memo{f}.npy',d['memo'])
    reports['grid'][str(f)]={str(k):{r:mouse_cells(vec(f,k,r)) for r in ('R4','A_R8')} for k in opts}
    out.write_text(json.dumps(reports,indent=2))
    print('scored grid',f,flush=True)
for f,d in D.items():
    tab=reports['folds'][str(f)]={}
    for r in ('R4','A_R8'):
        best=max(opts,key=lambda k:vec(9-f,k,r).mean())
        probe=best if best!='base' else max(opts[1:],key=lambda k:vec(9-f,k,r).mean())
        b,t,p=probe
        control=[]; frac=[]
        for m in (0,1):
            rng=np.random.default_rng(92751+f*10+m)
            sig=signals(d,m,D[9-f],[derange(rng) for j in range(4)],t)
            ls,accept=gated(d,m,sig,b,p);frac.append(accept)
            control.append(evaluate(d,m,ls)[r])
        base=vec(f,'base',r); v=vec(f,best,r)
        tab[r]={'baseline':mouse_cells(base),'selected':best,'true':mouse_cells(v),'paired':T.stats(v,base),'control_probe':probe,'control':T.stats(np.stack(control),base),'active_probe_real':T.stats(vec(f,probe,r),base),'real_accepted_fraction':[rates[f,m,probe] for m in (0,1)],'negative_accepted_fraction':frac}
        print(f,r,tab[r],flush=True)
    np.save(cache/f'gate_memo{f}.npy',d['memo'])
reports['status']='complete'
reports['promote']={r:all(reports['folds'][str(f)][r]['paired']['delta']>=.30 and reports['folds'][str(f)][r]['paired']['z']>=2.5 and reports['folds'][str(f)][r]['control']['delta']<=0 for f in D) for r in ('R4','A_R8')}
out.write_text(json.dumps(reports,indent=2))
cp.shutdown()

