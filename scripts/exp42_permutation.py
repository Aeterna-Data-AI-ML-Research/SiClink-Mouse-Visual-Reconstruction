"""Estimate full-permutation posterior marginals with fixed-block Gibbs sampling."""
from itertools import permutations
import numpy as np
from scipy.special import expit,softmax
from scripts.exp32_expected_ocf import posterior
from siclink.exp28_krr_assign.features import assign


def proposal_groups(p,k,rng):
    n=len(p)
    root=np.sqrt(p)
    similar=root@root.T
    np.fill_diagonal(similar,-np.inf)
    width=min(40,n-1)
    near=np.argpartition(similar,-width,axis=1)[:,-width:]
    groups=[]
    for j in range(32):
        order=rng.permutation(n)
        if j<6:
            groups.append(order[:n//k*k].reshape(-1,k))
            continue
        used=np.zeros(n,dtype=bool)
        formed=[]
        pointer=0
        for i in order:
            if used[i]:
                continue
            if len(formed)==n//k:
                break
            current=[i]
            used[i]=True
            neighbors=near[i][~used[near[i]]]
            if len(neighbors):
                for m in rng.choice(neighbors,min(k-1,len(neighbors)),replace=False):
                    current.append(m)
                    used[m]=True
            while len(current)<k:
                while used[order[pointer]]:
                    pointer+=1
                m=order[pointer]
                current.append(m)
                used[m]=True
            formed.append(current)
        groups.append(np.asarray(formed))
    return groups


def marginals(logits,temp,seed=42,burn=1300,samples=650):
    # The row/column offsets cancel in every valid permutation probability.
    x=logits-logits.mean(1,keepdims=True)
    x-=x.mean(0)
    x/=max(float(np.median(x.std(1)))*temp,1e-6)
    p=posterior(logits,temp)
    n=len(x)
    rng=np.random.default_rng(seed)
    pairs=proposal_groups(p,2,rng)
    triples=proposal_groups(p,3,rng)
    orders=np.array(list(permutations(range(3))))
    estimates=[]
    for chain in range(2):
        a=assign(x if chain==0 else x+rng.gumbel(size=x.shape))
        counts=np.zeros((n,n),dtype='f')
        row=np.arange(n)
        for step in range(burn+samples*3):
            if step%5:
                ij=pairs[rng.integers(len(pairs))]
                i,j=ij.T
                ai,aj=a[i],a[j]
                swap=rng.random(len(i))<expit(x[i,aj]+x[j,ai]-x[i,ai]-x[j,aj])
                a[i[swap]],a[j[swap]]=aj[swap],ai[swap]
            else:
                group=triples[rng.integers(len(triples))]
                current=a[group]
                values=np.zeros((len(group),6))
                for pos in range(3):
                    values+=x[group[:,pos,None],current[:,orders[:,pos]]]
                prob=softmax(values,axis=1)
                choice=np.minimum((rng.random(len(group))[:,None]>np.cumsum(prob,axis=1)).sum(1),5)
                a[group]=np.take_along_axis(current,orders[choice],axis=1)
            if step>=burn and (step-burn)%3==0:
                counts[row,a]+=1
        estimates.append(counts/samples)
    distance=float(np.abs(estimates[0]-estimates[1]).sum(1).mean()/2)
    average=(estimates[0]+estimates[1])/2
    assert np.allclose(average.sum(0),1,atol=1e-5) and np.allclose(average.sum(1),1,atol=1e-5)
    return average,p,distance
