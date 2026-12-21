"""Explain the historical retrieval lift from exp70 to EXP215 and reranker transitions."""
from scripts.exp216_calibration import *
def transition(a,b):
    out={}
    x=a['rank']<=100
    y=b['rank']<=100
    new=a['score'];old=b['score']
    for name,mask in [('gained',x&~y),('lost',y&~x),('both',x&y),('neither',~x&~y)]:
        n=int(mask.sum())
        d=new[mask]-old[mask]
        rr=a if name!='lost' else b
        out[name]=dict(n=n,top10=int((rr['rank'][mask]<=10).sum()),top1=int((rr['rank'][mask]==1).sum()),
            chosen=int((rr['pred'][mask]==rr['truth'][mask]).sum()),ocf_total_contribution=float(d.sum()/len(new)),
            avg_delta=float(d.mean()) if n else None,median_rank=float(np.median(rr['rank'][mask])) if n else None)
    return out
def run():
    report={}
    for f in range(2):
        refs=[];ships=[]
        for m in mice:
            ref=reference(f,m)
            z=np.load(root/f'runs/exp70_union_reranker/f{f}_{m}.npz')
            s=dict(score=z['score'],truth=z['truth'],pred=z['pred'],**cat([metrics(get("outer","ship",(f,m,j))) for j in range(3)]))
            np.testing.assert_array_equal(s['rank']<=100,z['new'])
            ships.append(s);refs.append(ref)
        report[str(f)]={k:transition(a,b) for k,a,b in zip(mice+('pooled',),refs+[cat(refs)],ships+[cat(ships)])}
    d.write(O/'extra217.json',report)
if __name__=='__main__':run()
