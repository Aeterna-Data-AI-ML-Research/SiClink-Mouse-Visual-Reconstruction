"""Follow-up. Cross-fitted exact OCF on inner changes, cold prediction replay and provenance."""
from scripts.exp216_calibration import *
from pathlib import Path
import shutil
GRID=[.9,.96,1.,1.06]
def inventory():
    relevant=[p for p in C.glob('*.npy') if p.name.startswith(('inner_','outer_')) and '_alt' not in p.name]
    relevant.extend([Path('scripts')/n for n in ['exp216_calibration.py','exp216_direct.py','exp216_data.py','exp209_decode.py','exp208_encoder.py']])
    relevant.extend([O/'freeze216.json',O/'inventory.json'])
    relevant.extend(root/f'runs/exp40_expected_utility/utility_f{f}.npy' for f in (0,1))
    relevant.extend(root/f'runs/exp43_matrix_completion/correction_f{f}.npz' for f in (0,1))
    return {str(p.relative_to(root) if p.is_absolute() else p):sha(p) for p in relevant}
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
    return dict(t=GRID[pick],cv=cv,oof_delta=float(oof.mean()),inner_delta=mat.mean(1).tolist(),shift=diagnostics)
def fit_direct(f):
    result={}
    with get_context('spawn').Pool(4) as pool:
        s=scorer(f,pool)
        for m in mice:
            dest=O/f'direct_{f}_{m}.json'
            if not dest.exists(): d.write(dest,train(f,m,s))
            result[m]=json.loads(dest.read_text())
    return result
def rerun(block,settings):
    f,m,j=block
    params=json.loads((O/'freeze216.json').read_text())[str(f)]
    return dict(**{'replay'+k:v for k,v in predict(block,params).items()},directT=power(get('outer','ref',block),settings[m]['t']))
if __name__=='__main__':
    inv=O/'inputs216.json'
    hashes=inventory()
    if inv.exists():assert hashes==json.loads(inv.read_text())
    else: d.write(inv,hashes)
    assert {str(f):fit(f) for f in (0,1)}==json.loads((O/'freeze216.json').read_text())
    arms=['globalT','mouseT','adaptiveT']
    evaluate('216b',['replay'+k for k in arms]+['directT'],'directT',fit_direct,rerun)
    for k in arms:
        for f in range(2):
            for m in mice:
                a,b=load(k,f,m),load('replay'+k,f,m)
                for name in a:np.testing.assert_array_equal(a[name],b[name])
    rep=json.loads((O/'exp216b.json').read_text())
    cfg=json.loads((O/'freeze216b.json').read_text())
    d.write(O/'extra216.json',dict(replay='every per-row field identical after independently regenerating temps and predictions; same verified exact score memo',grid=GRID,params=cfg,measurements=[{k:{n:r[n] for n in ['ocf','delta_mean','z','ci95']} for k,r in rep['folds'][str(f)]['directT'].items()} for f in range(2)]))
