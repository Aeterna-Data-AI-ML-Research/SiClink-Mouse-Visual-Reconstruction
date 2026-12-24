"""Band-wise action regret using actual binary scores, with an infeasible oracle."""
from scripts.exp216_calibration import *
def run():
    detail=json.loads((O/'gray_details.json').read_text())
    report=dict(timing=json.loads((O/'graybench.json').read_text()),rules=json.loads((O/'freeze218.json').read_text()))
    report['wall_s']=float((O/'grayprep.log').read_text().strip().split()[-1])
    for f in range(2):
        groups={i:[] for i in range(4)}
        for m in mice:
            a=reference(f,m)
            extra=[np.load(root/f'runs/exp70_union_reranker/f{f}_{m}.npz')]+[np.load(e.cache/f'e{k}_f{f}_{m}.npz') for k in ['212','215','215multiscale']]
            preds=np.stack([a['pred']]+[z['pred'] for z in extra])
            scores=np.stack([a['score']]+[z['score'] for z in extra])
            disagreement=(preds!=preds[0]).any(0)
            for j in range(3):
                order=np.argsort(a['entropy'][j*N:(j+1)*N])+j*N
                for i,ix in enumerate(np.array_split(order,4)):
                    groups[i].append(np.column_stack([scores[0,ix],scores[:,ix].max(0),disagreement[ix]]))
        result={}
        for i in range(4):
            x=np.vstack(groups[i])
            cur=[z for z in detail if z['f']==f and z['band']==i]
            assert len(cur)==18
            delta=np.array([z['delta'] for z in cur])
            keep=np.array([z['keep'] for z in cur])
            result[str(i)]=dict(n=len(x),base=float(x[:,0].mean()),five_action_oracle=float(x[:,1].mean()),
                oracle_regret=float((x[:,1]-x[:,0]).mean()),disagree=float(x[:,2].mean()),
                tried=len(cur),kept=int(keep.sum()),mean_all_attempts=float(delta.mean()),wins=int((delta>0).sum()),
                avg_on_accepted=float(delta[keep].mean()) if keep.any() else None,
                contribution=float(delta[keep].sum()/14448))
        a,b=[cat([load(k,f,m) for m in mice]) for k in ('grayLearn','grayMC')]
        report[str(f)]=dict(bands=result,learn_vs_mc=compare(a,b))
    d.write(O/'extra218.json',report)
if __name__=='__main__': run()
