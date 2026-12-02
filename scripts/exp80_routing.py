"""Fit a deployment-available Task 1 router on two glyph-disjoint discovery galleries."""
import json
import numpy as np
from scripts.exp80_glyph_experts import ARMS, FAMILIES, OUT, paired_sample_bootstrap_z


def fit():
    deltas = np.zeros((2,6,4))
    counts = np.zeros((2,6))
    for k,f in enumerate((4,5)):
        with np.load(OUT/f't1_{f}.npz') as z:
            routing_group = z['families'][z['identities'][:,0]]
            scores = z['values']
        for g in range(6):
            use = routing_group==g
            counts[k,g] = use.sum()
            for i in (2,3):
                deltas[k,g,i] = (scores[:,i]-scores[:,0])[use].sum()
    gains = deltas / counts[:,:,None]
    weights = deltas.sum(0) / counts.sum(0)[:,None]
    eligible = (gains>0).all(0)
    policy = np.where(eligible,weights,0).argmax(1)
    return policy, gains


def main():
    policy, gains = fit()
    definition = {name:ARMS[policy[i]] for i,name in enumerate(FAMILIES)}
    (OUT/'routing_policy.json').write_text(json.dumps(dict(policy=definition,discovery_deltas=gains.tolist()),indent=2))
    print('routed experts',definition,flush=True)
    for f in (0,1):
        with np.load(OUT/f't1_{f}.npz') as z:
            labels = z['families'][z['identities'][:,0]]
            expert = policy[labels][:,None,:]
            scores,top,choices = [np.take_along_axis(z[key],expert,axis=1)[:,0] for key in
                                  ('values','identities','choices')]
            base = z['values'][:,0]
            r = dict(ocf=float(scores.mean()),top1=float(np.mean(top==np.arange(top.shape[1]))),
                     final_identity=float(np.mean(choices==np.arange(top.shape[1]))),
                     rerouted=int((expert!=0).sum()),queries=expert.size,
                     **paired_sample_bootstrap_z(scores.mean(0),base.mean(0),seed=80+f))
            np.savez_compressed(OUT/f'router{f}.npz',scores=scores,base=base,ids=z['ids'],expert=expert[:,0])
        (OUT/f'router{f}.json').write_text(json.dumps(r,indent=2))
        print(f,r,flush=True)


if __name__=='__main__':
    main()
