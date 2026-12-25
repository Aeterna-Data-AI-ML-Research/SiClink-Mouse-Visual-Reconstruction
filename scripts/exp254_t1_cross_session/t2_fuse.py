"""EXP254: combine the published v10 Task 2 picks with the EXP192 test posterior. No labels exist, so nothing here is a score.

Noisy-channel model: P(v10 picks v | truth g) = a if v == g, else (1-a) * softmax over v of b * blurred correlation(v, g).
a and b maximise the likelihood of the v10 picks under the EXP192 posterior. The posterior is then p(g)^c * P(v | g), made one-to-one.
c < 1 allows for errors that both decoders share because they read the same spikes.
Control: v10 picks shuffled over trials must give a near 0 and leave no gain.
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp252_neuroclip_t3'))
from nc import DATA, OUT as X2, REPO, N, pictures
from fuse4 import blur_unit, sink, util
OUT = REPO / 'runs/exp254_t1_cross_session'; pix = (pictures()[0] >= 128).astype('f4'); u = util(); S = torch.as_tensor(blur_unit(pix, 2) @ blur_unit(pix, 2).T); key = {(p.astype('u1') * 255).tobytes(): i for i, p in enumerate(pix)}


def channel(b):
    q = b * S; q = q.clone(); q.fill_diagonal_(-1e9); return q - torch.logsumexp(q, 0, keepdim=True)      # [v, g], normalised over v


def main():
    e, v10 = np.load(X2 / 'ours_t1t2.npz'), np.load(X2 / 'v10_t1t2.npz'); ar = torch.arange(N); out = {}
    for m in ('mice1', 'mice2'):
        f = OUT / f't2_exp192_{m}.npz'
        if not f.exists(): continue
        z = np.load(f); ids = z['ids']; k = f'task2_{m}_session5'; pos = {s: i for i, s in enumerate(e[k + '_ids'].tolist())}; o = np.array([pos[s] for s in ids])
        v = torch.as_tensor([key[x.tobytes()] for x in v10[k][o]]); same = np.mean([key[(x >= 128).astype('u1').tobytes() if 0 else ((x >= 128).astype('u1') * 255).tobytes()] == p for x, p in zip(e[k][o], z['pick'])])
        L = torch.log_softmax(torch.as_tensor(z['logits']) / float(z['tau']), 1); base = float(util_mean(sink(L)))
        print(m, 'picks equal to the submitted EXP192 rows', round(float(same), 4), '| EXP192 mean max posterior', round(float(L.exp().amax(1).mean()), 3), '| EXP192 = v10', round(float((torch.as_tensor(z["pick"]) == v).float().mean()), 3))
        for lab, vv in (('v10', v), ('shuffled', v[torch.as_tensor(np.random.default_rng(0).permutation(N))])):
            best = None
            for b in (0., 4., 8., 12., 16., 24.):
                C = channel(b)[vv]                                                           # [trial, g]
                off = torch.logsumexp(L + C, 1); on = L[ar, vv]
                for a in np.r_[.001, np.arange(.02, .96, .02)]:
                    ll = float(torch.logaddexp(on + np.log(a), off + np.log(1 - a)).mean())
                    if best is None or ll > best[0]: best = (ll, float(a), b)
            print('  ', lab, 'estimated accuracy a', round(best[1], 3), 'similarity slope', best[2], 'loglik', round(best[0], 3))
            if lab == 'shuffled': break
            a, b = best[1:]; C = channel(b)[vv] + np.log(1 - a); C[ar, vv] = np.log(a)
            for c in (0., .4, .7, 1.):
                p = sink(c * L + C); act = (p @ u.T).argmax(1); ev, en = (p * u[vv]).sum(1), (p * u[act]).sum(1)
                print(f'   c {c}: changed {float((act != vv).float().mean()):.3f}, now = EXP192 {float((act == torch.as_tensor(z["pick"])).float().mean()):.3f}, distinct {len(act.unique())} (v10 {len(vv.unique())}), model-expected OCF v10 {ev.mean():.2f} -> {en.mean():.2f}', flush=True)
                out[f'{m}_c{c}'] = act.numpy()
        out[f'{m}_ids'] = ids; out[f'{m}_v10'] = v.numpy()
    np.savez(OUT / 't2_fused.npz', **out)


def util_mean(p): return (p @ u.T).amax(1).mean()


if __name__ == '__main__': main()
