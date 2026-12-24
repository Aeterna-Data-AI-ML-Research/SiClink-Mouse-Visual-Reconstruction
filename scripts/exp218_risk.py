"""Risk and calibration within the fixed 144 outer actions. Descriptive only."""
from scripts.exp218_gray import *
def audit():
    details=json.loads((O/'gray_details.json').read_text())
    rng=np.random.default_rng(218091)
    report={}
    for f in range(2):
        orig={m:np.load(e.cache/f'e215multiblend_f{f}_{m}.npz')['score'] for m in mice}
        data=[r for r in details if r['f']==f]
        truth=np.array([r['delta'] for r in data])
        scores=np.array([orig[r['m']][r['row']] for r in data])
        gate=np.array([r['keep'] for r in data])
        exact=scores>=99.999
        random=[]
        for seed in range(2000):
            ix=rng.choice(len(data),gate.sum(),replace=False)
            random.append(float(truth[ix].sum()/14448))
        res={'random_same_count_mean':float(np.mean(random)),'random_same_count_interval':np.quantile(random,[.025,.975]).tolist()}
        for name in ('mc','learn'):
            pred=np.array([r[name] for r in data])
            ok=(pred>0) if name=='mc' else gate
            res[name]=dict(accepted=int(ok.sum()),accepted_wins=int((truth[ok]>0).sum()),mae=float(abs(pred-truth).mean()),
                avg_predicted=float(pred[ok].mean()),avg_observed=float(truth[ok].mean()),worst=float(truth[ok].min()),
                exact_before=int(exact.sum()),lost_exact=int((exact&ok&(truth<-.001)).sum()),max_delta=float((100-scores[ok]).sum()/14448))
        report[f]=res
    return report
def repeat():
    # One fixed pair per block. Rotate quartiles, never select on observed gain.
    torch.set_num_threads(1)
    with get_context('spawn').Pool(4) as pool:
        jobs=[];records=[]
        for key,block in enumerate(blocks):
            f,m,j=block
            indices=np.load(C/f'sample_outer_{stem(*block)}.npy')[(key%4)*PER:][:2]
            ids=e.load_fold_ids(f).seen
            y=np.load(e.paths.official/'train/pictures.npz')['images'][ids]
            rng=np.random.default_rng(118000+key)
            p=get("outer","ref",block)[indices]
            base=np.stack([np.load(rowpath("outer",block,i))["base"] for i in indices])
            draws=np.stack([rng.choice(N,size=STEPS*DRAWS+VAL,p=z.astype("d")/z.sum(dtype='d')) for z in p])
            pix=(y>=128).astype('B')*255
            jobs.append(('repeat',block,indices,base,pix[draws[:,:-VAL]].reshape(2,STEPS,DRAWS,64,64),pix[draws[:,-VAL:]],np.zeros((2,4))))
            records.extend([(block,i,y[i]) for i in indices])
        pool.map(optimize,jobs,chunksize=1)
    agg=[]
    rule=json.loads((O/'freeze218.json').read_text())
    for block,i,y in records:
        f,m,j=block
        a,b=[dict(np.load(rowpath(split,block,i))) for split in ('outer','repeat')]
        for side in [a,b]:
            x=np.r_[a['features'][:4],side['features'][-2:]]
            r=rule[str(f)]
            side['accept']=x[-2]>0 and ((x-r['center'])/r['scale'])@r['weight']+r['bias']>0
        first,second,old=px.eval_ocf_uint8(np.stack([a['gray'],b['gray'],a['base']]),np.stack([y]*3))
        agg.append((a['accept'],b['accept'],first-old,second-old))
    x=np.asarray(agg)
    return dict(n=len(x),decision_changes=int((x[:,0]!=x[:,1]).sum()),mean_abs_delta_movement=float(abs(x[:,2]-x[:,3]).mean()),initial=float(x[:,2].mean()),repeat=float(x[:,3].mean()))
if __name__=='__main__':
    d.write(O/'risk218.json',audit())
    d.write(O/'repeat218.json',repeat())
