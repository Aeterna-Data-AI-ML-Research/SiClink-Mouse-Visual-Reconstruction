"""Repeat-aware conditional count score with gamma rising factorial correction."""
import numpy as np

from scripts.run_exp29_gain39_timing import gain_ll


def dispersion_score(counts,rate,w,n,dispersion):
    # A power likelihood for integer counts, with fixed weighted template mass.
    # For dispersion -> 0 the extra term vanishes and the profiled Poisson score returns.
    mu=np.maximum(rate,.01)
    totals=mu@w
    alpha=mu*(n*totals.mean()/np.maximum(totals,1e-8)/dispersion)[:,None]
    score=gain_ll(counts,mu,w)
    # Only nonzero offsets matter; group sparse tail events by column to avoid dense tail GEMMs.
    for k in range(2,int(counts.max())+1):
        rows,cols=np.nonzero(counts>=k)
        if not len(rows):
            break
        correction=np.log1p((k-1)/alpha)
        if len(rows)>4*len(counts):
            score+=((counts>=k)*w)@correction.T
        else:
            for i,j in zip(rows,cols):
                score[i]+=w[j]*correction[:,j]
    return score
