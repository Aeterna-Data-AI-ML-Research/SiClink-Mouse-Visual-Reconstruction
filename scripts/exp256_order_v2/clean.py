"""EXP256: cleaned vectors (own-character response removed from the 40-90 ms part and from the state) for the solver.
usage: clean.py fast_tag out_tag"""
import sys; import numpy as np, torch
from nce import OUT, dev; from bound import parts; from evoked import remove, mouse_tokens, states
def build(fast, out, be=.5):
    for m in ('mice1', 'mice2'):
        if all((OUT / f'tw{out}_{m}_{j}.npz').exists() for j in range(1, 5)): continue
        R, T = mouse_tokens(m); P = [parts(m, s, fast) for s in range(1, 5)]; B2 = remove([p[2] for p in P], T, m); Z = states(m); c = lambda x: x.cpu().numpy().astype('f4')
        for j in range(4): a, b1, b2, _ = P[j]; np.savez(OUT / f'tw{out}_{m}_{j+1}.npz', a=c(a), b=c(b1 + be * B2[j] * b2.std(0)), z=c(Z[j][0]), zr=c(Z[j][1]), label=R[j].label, kind=R[j].kind)
if __name__ == '__main__': build(sys.argv[1], sys.argv[2])
