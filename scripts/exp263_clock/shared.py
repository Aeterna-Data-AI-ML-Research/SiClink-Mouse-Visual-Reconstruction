"""EXP263: do the cut stretches fall at the same places in different recordings (the order is shared)? Evidence of the known trials of recording a against the rhythm's prediction from recording b, also moved by up to 40 places.
Bits per known trial of a, beyond its own cut share; own recording with the place left out as the yardstick.      usage: shared.py"""
import numpy as np
import cuthmm as H
nm = [str(x) for x in H.names]
P, LA, PI = [], [], []
for n in nm:
    Q, La, L, pi, ev, o, h, K = H.place_prob(n)
    x = np.where(np.isfinite(La), La, 1.)
    P.append(Q); LA.append(La); PI.append(pi)
def bits(a, Q):
    ok = np.isfinite(LA[a]) & np.isfinite(Q); x, q, pi = LA[a][ok], Q[ok], PI[a]
    q = q.clip(1e-3, .999)
    return (np.log2(1 - q + q * x) - np.log2(1 - pi + pi * x)).mean()
def corr(a, Q):
    ok = np.isfinite(LA[a]) & np.isfinite(Q); y = (LA[a][ok] > 1).astype(float)
    return np.corrcoef(y, Q[ok])[0, 1]
def move(Q, s):
    R = np.full_like(Q, np.nan)
    for p, q in H.chains:
        if len(q) > abs(s): R[p, q] = np.roll(Q[p, q], s)
    return R
n = len(nm)
print('correlation of "silent end" (rows) with the predicted chance of a cut from the recording in the column; error about .010')
C = np.array([[corr(a, P[b]) for b in range(n)] for a in range(n)])
print('        ' + ' '.join(x[4:] for x in nm))
for a in range(n): print(nm[a][4:], ' '.join(f'{v:+.3f}' for v in C[a]))
best = []
for a in range(n):
    for b in range(n):
        if a != b:
            v = [corr(a, move(P[b], s)) for s in range(-40, 41, 2)]
            best.append((max(v), nm[a][4:], nm[b][4:], int(np.argmax(v)) * 2 - 40))
print('strongest of all pairs when moved by -40 to 40 places:', [(round(float(v), 3), a, b, s) for v, a, b, s in sorted(best, reverse=True)[:8]])
