"""Uncertainty-weighted cross-session evidence for the unseen-character task."""
import json
import sys
import numpy as np
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence
from scripts.exp44_unseen_utility import run
from scripts.run_exp29_gain39_timing import gain_ll
from scripts.supervise_exp32 import RUNS,launch,wait_path

def soft_sessions(counts,rates,weights,extra,utility,nrepeat,mix,logits):
    gains=[x.mean(0)+.001 for x in counts]
    for step in range(6):
        probs=[posterior(x,.28) for x in logits]
        empirical=[(p.T@y)/(nrepeat*np.maximum(p.sum(0)[:,None],1e-8)) for p,y in zip(probs,counts)]
        updated=[]
        for i in range(len(counts)):
            shared=np.mean([x*(gains[i]/gains[j]) for j,x in enumerate(empirical) if j!=i],axis=0)
            rate=(1-mix)*rates[i]+mix*shared
            updated.append(add_evidence(gain_ll(counts[i],rate,weights[i]),extra[i],1.5))
        logits=updated
    return [np.argmax(posterior(x,.22)@utility.T,axis=1) for x in logits]

def main():
    out=RUNS/'exp46_soft_sessions'
    if len(sys.argv)>1:
        run(int(sys.argv[1]),list(map(float,sys.argv[2:])),soft_sessions,out)
        return
    out.mkdir(exist_ok=True)
    (out/'NOTES.md').write_text('Replace the hard cross-session response update by a simultaneous soft posterior update. Six iterations at 0.28 starting from the reference cross-session solution, with source mixing 0.20 or 0.40, and the same final expected OCF decision at 0.22. Compare against exp44 at 0.22 on identical complete folds. Require +0.50 on discovery folds and positive effects on both reserve and fresh folds. All training and test data, folds, seeds and binning are inherited from exp44.\n')
    mixes=[.2,.4]
    for f in range(6):
        if not wait_path(RUNS/'exp44_unseen_utility'/f't0.22_f{f}.json'): return
        if not launch(['scripts/exp46_soft_sessions.py',str(f),*map(str,mixes)],out/f'f{f}.log'): return
        results={t:json.loads((out/f't{t:.2f}_f{f}.json').read_text())['delta_mean'] for t in mixes}
        if f==1:
            d={t:min(results[t],json.loads((out/f't{t:.2f}_f0.json').read_text())['delta_mean']) for t in mixes}
            best=max(d,key=d.get)
            if d[best]<.5: break
            mixes=[best]
        if f>=2 and min(results.values())<=0: break
    (out/'finished').touch()

if __name__=='__main__':
    main()
