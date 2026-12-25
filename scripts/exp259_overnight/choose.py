"""EXP259: which character to draw? Compares rules on the hidden trials with the table of official scores between characters (table2.npy).      usage: choose.py mouse decode [decode2 ...]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp256_order_v2'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp252_neuroclip_t3'))
import os
os.chdir(Path(__file__).resolve().parents[1] / 'exp256_order_v2')
from imgs import OUT, X2, G, hidden
m = sys.argv[1]
U = np.load(X2 / 'table2.npy').astype('f4')
print('table', U.shape, 'diagonal', U.diagonal().mean().round(2), 'off', U.mean().round(2), 'symmetric within', np.abs(U - U.T).mean().round(2))
for n in sys.argv[2:]:
    Q = np.concatenate([np.load(OUT / f'ctx_{n}_{m}_{j}.npy')[G:].astype('f4') for j in range(1, 5)])
    T = np.concatenate([hidden(m, j) for j in range(1, 5)])
    Q /= Q.sum(1, keepdims=True)
    i = np.arange(len(T))
    sc = lambda a: U[a, T]
    base = None
    top = Q.max(1)
    for name, th, g in (('likeliest', 0, 1), ('rule now (.5)', .5, 1), ('.7', .7, 1), ('always expected', 2, 1), ('expected, sharper 1.3', 2, 1.3), ('expected, sharper 1.6', 2, 1.6), ('expected, flatter .8', 2, .8), ('expected, flatter .6', 2, .6)):
        q = Q**g
        q /= q.sum(1, keepdims=True)
        a = np.where(top > th, Q.argmax(1), (q @ U.T).argmax(1))
        s = sc(a)
        base = s if name.startswith('rule') else base
        d = 0 if base is None else (s - base)
        print(f'{m} {n} {name:24s} score {s.mean():.2f}  against the rule {np.mean(d):+.3f} +- {np.std(d) / len(T)**.5:.3f}; claimed {float((U[a] * q).sum(1).mean()):.2f}')
    a = Q.argmax(1)
    w = a != T
    print(f'   wrong answers score {sc(a)[w].mean():.2f}; best possible stand-in among all characters except the true one {np.where(np.eye(G, dtype=bool)[T], 0, U[:, T].T).max(1)[w].mean():.2f}')
