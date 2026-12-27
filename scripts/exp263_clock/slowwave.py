"""EXP263: do slow brain rhythms (2 to 40 Hz) run on across the borders of trials? Activity in 10 ms bins along the longest chains of the order, usual response (per bin) and the character's mean count taken out;
autocovariance of the main directions of the population over lags up to 2 s from pairs of KNOWN trials; control: the same trials in random places. A rhythm shows as waves in the lag curve beyond 250 ms.
usage: slowwave.py mouse"""
import sys
import numpy as np
from cuthmm import G, N, D_, chains, J, names
m = sys.argv[1]
B, T = 300, 25
for j in range(1, 5):
    nm = f'{m}_{j}'
    z = np.load(D_ + f'train/{m}/session{j}.npz')
    tp, s, u = z['trial_ptr'], z['spike_samples'], z['unit_index']
    n = len(tp) - 1; U = int(u.max()) + 1
    H = np.zeros((n, T, U), 'f4')
    np.add.at(H, (np.repeat(np.arange(n), np.diff(tp)), np.minimum(s // B, T - 1), u), 1)
    o = np.argsort(z['target'], kind='stable').reshape(G, 4)
    M = H.mean(0)
    sd = np.sqrt(M.mean(0) + 1e-3)
    X = (H - M) / sd                                                         # usual response out
    C = X[o].mean(1)                                                         # character's own mean (4 repeats), out with the trial left out
    Y = np.empty_like(X)
    Y[o] = X[o] - .6 * (C[:, None] * 4 - X[o]) / 3
    # directions: largest covariance between neighbouring 10 ms bins (shared, not Poisson)
    a, b = Y[:, 1:].reshape(-1, U), Y[:, :-1].reshape(-1, U)
    S = a.T @ b / len(a); S = (S + S.T) / 2
    w, V = np.linalg.eigh(S); V = V[:, np.argsort(-w)[:6]]
    Z = np.concatenate([Y @ V, Y.sum(2, keepdims=True) / U**.5], 2)         # [trial, bin, 7]
    Z -= Z.mean(0)
    post = J['post'][names.index(nm)]; ps, sure = post.argmax(2), post.max(2) > .9
    at = np.full((5, G), -1)
    for k in range(4):
        c = np.flatnonzero(sure[:, k]); at[ps[c, k], c] = o[c, k]
    rng = np.random.default_rng(0)
    def curve(at):
        L = 8 * T
        num, den = np.zeros((L, Z.shape[2])), np.zeros(L)
        for p, q in chains:
            t = at[p, q]
            if len(q) < 30: continue
            F = np.zeros((len(q) * T, Z.shape[2]), 'f4'); O = np.zeros(len(q) * T, 'f4')
            k = np.flatnonzero(t >= 0)
            F.reshape(len(q), T, -1)[k] = Z[t[k]]; O.reshape(len(q), T)[k] = 1
            nf = 2**int(np.ceil(np.log2(len(F) + L)))
            f = np.fft.rfft(F, nf, axis=0); g = np.fft.rfft(O, nf)
            num += np.fft.irfft(np.abs(f)**2, nf, axis=0)[:L]; den += np.fft.irfft(np.abs(g)**2, nf)[:L]
        return num / den[:, None], den
    A, den = curve(at)
    at2 = at.copy(); k = at2 >= 0; at2[k] = rng.permutation(at2[k])
    Ac, _ = curve(at2)
    var = A[0]
    se = var / np.sqrt(den[100])
    # wave part beyond 250 ms: power spectrum of the lag curve 250 to 2000 ms after a smooth fall is removed
    lag = np.arange(25, 200)
    f = np.arange(1, 40, .5)
    def wave(A):
        R = A[lag] / var
        k = np.exp(-.5 * (np.arange(-25, 26) / 10)**2); k /= k.sum()
        R = R - np.stack([np.convolve(np.pad(R[:, i], 25, mode='edge'), k, 'valid') for i in range(R.shape[1])], 1)
        w_ = np.hanning(len(lag))[:, None]
        return np.abs(np.exp(-2j * np.pi * f[:, None] * lag[None] * .01) @ (R * w_)) / np.sqrt((w_**2).sum()) * np.sqrt(den[100])     # in standard errors of one lag
    W, Wc = wave(A), wave(Ac)
    print(f'{nm}: {U} units; lag curve of direction 1..6 and of the sum at 10, 50, 100, 200, 300, 500, 1000, 1900 ms (share of variance, x1000):')
    for d in range(7): print('   ', ' '.join(f'{1000 * A[l, d] / var[d]:7.1f}' for l in (1, 5, 10, 20, 30, 50, 100, 190)), f'| error {1000 * se[d] / var[d]:.1f} | strongest wave {W[:, d].max():.1f} at {f[W[:, d].argmax()]:.1f} Hz (control {Wc[:, d].max():.1f} at {f[Wc[:, d].argmax()]:.1f})')
