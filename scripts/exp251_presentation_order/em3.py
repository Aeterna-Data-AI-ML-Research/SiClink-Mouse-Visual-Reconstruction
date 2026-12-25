# Joint recovery of glyph->next-glyph links from continuity of neural activity. Low memory: LR blocks are computed on the fly.
# pi[g,h] = P(h directly follows g somewhere among the training slots).   usage: em.py tag iters workers rec rec ...  (rec = mouse_session)
import os, sys, time
from multiprocessing import get_context
import numpy as np
G = 2748; N = 4 * G; Q0 = .465; ROW = 4 * (1 - Q0); B = 229    # Q0 = share of slots that are not training trials
def prep(r):
    if os.path.exists(f'pq3_{r}.npz'): return
    m = r.split('_')[0]; T = .5 if m.startswith('mice1') else .6; z = np.load(f'train_{r}.npz'); o = np.argsort(z['y'], kind='stable'); C = z['C']; U = C.shape[1]
    def feat(a, b):
        x = np.sqrt(C[..., a:b].sum(-1, dtype=np.float32)[o] + .375).reshape(G, 4, U); x = (x - x.mean(1, keepdims=True)).reshape(-1, U); return x / (x.std(0) + 1e-3)
    H = lambda *w: np.hstack([feat(*q) for q in w])
    def raw(a, b): x = np.sqrt(C[..., a:b].sum(-1, dtype=np.float32)[o] + .375); return (x - x.mean(0)) / (x.std(0) + 1e-3)
    X = np.hstack([raw(0, 12), raw(12, 25), H((0, 12), (12, 25))]); Y = np.hstack([raw(25, 33), feat(33, 50)]); W = np.linalg.solve(X.T @ X + 4000 * np.eye(4 * U, dtype=np.float32), X.T @ Y)
    R = Y - X @ W; A = np.linalg.inv(.5 * R.T @ R / N + .5 * np.diag((R ** 2).mean(0))).astype(np.float32); P = np.hstack([raw(25, 37), raw(37, 50), H((25, 37), (37, 50))]) @ W
    PA = T * (P @ A); c = -.5 * (PA * P).sum(1); Q = np.hstack([raw(0, 8), feat(8, 25)]); mx = np.full(N, -np.inf, np.float32); J = lambda k: PA[k:k + 916] @ Q.T + c[k:k + 916, None]; tot = np.zeros(N)
    for k in range(0, N, 916): mx = np.maximum(mx, J(k).max(0))
    for k in range(0, N, 916): tot += np.exp(J(k) - mx).sum(0, dtype=np.float64)
    np.savez(f'pq3_{r}.npz', PA=PA, c=c, Q=Q, col=(mx + np.log(tot / N)).astype(np.float32))
def rec(a):
    r, tag = a; prep(r); z = np.load(f'pq3_{r}.npz'); PA, c, Q, col = z['PA'], z['c'], z['Q'], z['col']; pi = np.load(f'pi_{tag}.npy')
    b = np.ones(N, np.float32); aa = np.ones(N, np.float32); S = np.empty((G, G), np.float32); its = 1 if np.ptp(pi) < 1e-9 else 2
    for it in range(its + 1):
        nb = np.full(N, Q0, np.float32)
        for g in range(0, G, B):
            k = slice(4 * g, 4 * (g + B)); E = PA[k] @ Q.T; E += c[k, None]; E -= col; np.clip(E, -15, 15, out=E); np.exp(E, out=E)
            wb = E * np.repeat(np.repeat(pi[g:g + B] / 16, 4, 0), 4, 1); wb /= b; aa[k] = Q0 + wb.sum(1); f = wb * (b / aa[k][:, None]); nb += f.sum(0)
            if it == its:
                E /= (aa[k][:, None] - wb).clip(.05); E /= (b - f).clip(.05); S[g:g + B] = np.log(E.reshape(-1, 4, G, 4).mean((1, 3)) + 1e-9)
        if it < its: b = nb
    return S
def norm(lo):  # log-odds -> probabilities with ROW expected links per row and column
    np.fill_diagonal(lo, -60); u = np.zeros((G, 1), np.float32); v = np.zeros((1, G), np.float32)
    for _ in range(12):
        p = 1 / (1 + np.exp(-np.clip(lo + u + v, -60, 60))); u += np.log(ROW / p.sum(1, keepdims=True)) * .7
        p = 1 / (1 + np.exp(-np.clip(lo + u + v, -60, 60))); v += np.log(ROW / p.sum(0, keepdims=True)) * .7
    return p.astype(np.float32)
if __name__ == '__main__':
    tag, n, w, recs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]; base = np.log(ROW / G); t = time.time()
    np.save(f'pi_{tag}.npy', np.full((G, G), ROW / G, np.float32))
    with get_context('spawn').Pool(w) as pool:
        for it in range(n):
            S = sum(pool.imap_unordered(rec, [(r, tag) for r in recs])); p = norm(base + S); np.save(f'pi_{tag}.npy', p); np.save(f'Sem_{tag}.npy', S)
            q = np.sort(p, axis=None)[::-1]
            print(f'{tag} it{it} {time.time()-t:.0f}s links p>.5: {(q>.5).sum()} p>.9: {(q>.9).sum()} | of ~{int(G*ROW)} true, expected correct at p>.5: {q[q>.5].sum():.0f}', flush=True)
