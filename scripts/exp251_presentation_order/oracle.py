# Ceiling check (diagnostic only, uses true neighbour identities): how much could links add if neighbours were decoded well?
import sys
import numpy as np
from lodo import grp, decode, sink, order, G
import lodo, em
m = sys.argv[1]
if __name__ == '__main__':
    lodo.D = {s: grp(s) for s in range(1, 5)}; I = np.arange(G); L = .3 * decode([1, 2, 3], 4)
    S = em.rec((f'{m}_4', 'flat4%s' % m)); LR = np.exp(S); np.fill_diagonal(LR, 1); LR /= LR.mean(1, keepdims=True); LR /= LR.mean(0, keepdims=True)
    pi = np.load('pi_h4.npy'); rng = np.random.default_rng(0)
    def acc(r): k = (r > r[I, I][:, None]).sum(1); return f'top1 {np.mean(k==0)*100:.1f}% top5 {np.mean(k<5)*100:.1f}% nll {-np.log(r[I,I]+1e-12).mean():.3f}'
    print(m, 'baseline', acc(sink(L)))
    for q in (.5, 1.):                                   # share of neighbours whose identity is known
        rho = np.full((G, G), (1 - q) / G, np.float32); rho[I, I] += q
        for nm, P in (('links', pi), ('scrambled', (lambda s: pi[s][:, s])(rng.permutation(G)))):
            print(m, f'neighbours known {q:.0%} {nm:9s}', acc(sink(L + order(P, rho, LR))))
