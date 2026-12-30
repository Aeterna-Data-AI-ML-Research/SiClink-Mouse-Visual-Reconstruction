"""EXP273: planted recipes for the check of readout.py. 300 "true" pictures are chosen from a recipe pool by a known rule; exp271_parts/pairstates.py ... sim=<file> then simulates their
responses (model prediction + model error + noise of 20 repeats), strikes each true picture itself from the candidates, and readout.py must find the rule again.
  A  geometry planted: inside at .85 to 1.0 of the donor's box, pulled to the box, regular weight; any family, any inner character
  B  stock planted: the inner character is one of 40 (drawn at random, seed below); any geometry
  C  nothing planted: 300 pictures at random (what the read-out shows when there is no rule)
No recording is read.      usage: simtruth.py pool   -> /tmp/siclink262/sim_<pool>_{A,B,C}.npz (truth, seed, and for B the stock)"""
import sys
import numpy as np
name = sys.argv[1]; z = np.load(f'/tmp/siclink260/pool{name}.npz'); P = z['par']; r = np.random.default_rng(11); n = len(P)
A = np.flatnonzero((P[:, 3] > .85) & (P[:, 3] < 1.0) & (P[:, 4] == 0) & (P[:, 5] == 1)); codes = np.unique(P[:, 2]); stock = r.choice(codes, 40, replace=False); B = np.flatnonzero(np.isin(P[:, 2], stock))
for k, j in (('A', A), ('B', B), ('C', np.arange(n))):
    t = r.choice(j, 300, replace=False); np.savez(f'/tmp/siclink262/sim_{name}_{k}.npz', truth=t, seed=ord(k), stock=stock); print(k, len(j), 'pictures fit the rule')
print('stock of B:', ''.join(chr(int(c)) for c in stock))
