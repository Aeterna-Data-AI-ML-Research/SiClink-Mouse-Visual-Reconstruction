"""Validate the full fallback policy and record all scoring dependencies."""
from scripts import exp216_direct as t
from scripts.exp216_calibration import *
import inspect
def nested(mat):
    testgroup=np.random.default_rng(991).permutation(mat.shape[1])%3
    oof=np.zeros(mat.shape[1]);choices=[]
    for g in range(3):
        a,b=[x for x in range(3) if x!=g]
        good=True
        for src,dst in [(a,b),(b,a)]:
            pick=mat[:,testgroup==src].mean(1).argmax()
            good &= mat[pick,testgroup==dst].mean()>0
        k=int(mat[:,testgroup!=g].mean(1).argmax()) if good else 2
        oof[testgroup==g]=mat[k,testgroup==g]
        choices.append(t.GRID[k])
    return dict(choices=choices,delta=float(oof.mean()))
GRID=t.GRID
def train(f,m,score):
    ids=e.load_fold_ids(f).seen
    idx=rows(f,m)
    u=d.util_t3(f)
    params=json.loads((O/'freeze216.json').read_text())[str(f)][m]
    vals=[];diagnostics=[]
    for j in range(3):
        block=(f,m,j)
        p=get('inner','ref',block)
        pred=[]
        record={}
        for split in ['inner','outer']:
            x=get(split,'ref',block)[idx]
            margin=np.partition(x@u.T,-2,axis=1)[:,-2:]
            record[split]=dict(bins=np.bincount(partition(x,params['edges']),minlength=4).tolist(),
              median_margin=float(np.median(margin[:,1]-margin[:,0])),entropy=float(entropy(x).mean()))
        diagnostics.append(record)
        for t in GRID:
            pred.append(ids[(power(p[idx],t)@u.T).argmax(1)])
        pred=np.stack(pred)
        changed=pred!=pred[2]
        truth=np.broadcast_to(ids[idx],pred.shape)
        base=np.broadcast_to(pred[2],pred.shape)
        out=np.zeros(pred.shape)
        if changed.any():
            out[changed]=score(pred[changed],truth[changed])-score(base[changed],truth[changed])
        vals.append(out)
        print('inner',block,int(changed.sum()),flush=True)
    mat=np.mean(vals,0)
    groups=np.random.default_rng(216).permutation(len(idx))%2
    oof=np.zeros(len(idx))
    cv=[]
    for g in (0,1):
        pick=int(np.argmax(mat[:,groups!=g].mean(1)))
        oof[groups==g]=mat[pick,groups==g]
        cv.append(dict(t=GRID[pick],val=float(oof[groups==g].mean())))
    pick=int(np.argmax(mat.mean(1))) if all(x['val']>0 for x in cv) else 2
    return dict(fully_nested=nested(mat),t=GRID[pick],cv=cv,oof_delta=float(oof.mean()),inner_delta=mat.mean(1).tolist(),shift=diagnostics)
def equal(y):
    a=np.argsort(y['conf'])
    return float(sum(abs((y['rank'][s]==1).sum()-y['conf'][s].sum()) for s in np.array_split(a,20))/len(a))
def deps():
    ps=[*C.glob('memo_*.npz'),*e.cache.glob('scores_f*.npz'),*e.cache.glob('fit_f*.npz'),*e.cache.glob('e215multiblend_f*.npz'),*O.glob('freeze216*.json'),root/'data/official_dataset/train/pictures.npz']
    for f in range(2):
        ps+=[root/f'.cache_tmp/exp95a_core/fold{f}_ids.npz',root/f'runs/t2_shift_stable_pseudo/f{f}/pairs.npz']
        ps.extend(root/f'runs/bowen_calibrated/pairs_f{f}_mice{i}.npz' for i in [1,2])
    ps+=[Path('scripts/exp216_nested.py'),Path('siclink/metrics.py'),Path('siclink/paired_gate.py')]
    return {str(p.relative_to(root) if p.is_absolute() else p):sha(p) for p in ps}
if __name__=='__main__':
    extra=json.loads((O/'extra216.json').read_text())
    d.write(O/'scoring216.json',deps())
    for f in range(2):
        a,b=[cat([load(k,f,m) for m in mice]) for k in ('adaptiveT','globalT')]
        extra[f'paired{f}']=dict(paired=compare(a,b),adaptive_equal_ece=equal(a),global_equal_ece=equal(b))
        with get_context('spawn').Pool(2) as pool:
            s=scorer(f,pool)
            for m in mice:
                got=train(f,m,s)
                prev=extra['params'][str(f)][m]
                assert got['t']==prev['t']
                np.testing.assert_allclose(got['inner_delta'],prev['inner_delta'])
                prev['fully_nested']=got['fully_nested']
    d.write(O/'extra216.json',extra)
