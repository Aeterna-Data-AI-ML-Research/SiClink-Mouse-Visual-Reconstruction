"""EXP256: run the sequence solver on the recordings. Known characters only (training + Task 1); Task 3 trials are background.
usage: real.py score_tag iters use_sessions held_sessions"""
import sys, time; import numpy as np, torch
from slots import Solver, dev; from tok import tokens, G, C1; from nce import OUT; from nce3 import make3
def load(tag, r):
    m, j = r.split('_'); z = np.load(OUT / f'tw{tag}_{r}.npz'); t = tokens(m, int(j), z['label'], z['kind']); o = np.argsort(np.where(t < 0, 9999, t), kind='stable')[:(t >= 0).sum()]; assert (t[o][:4 * G] == np.repeat(np.arange(G), 4)).all() and (t[o][4 * G:] == np.repeat(np.arange(G, G + C1), 20)).all()
    return dict(a=torch.as_tensor(z['a'][o]).to(dev), b=torch.as_tensor(z['b'][o]).to(dev), order=o)
if __name__ == '__main__':
    tag, iters, use, held = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','), sys.argv[4].split(',') if len(sys.argv) > 4 else []; rec = lambda js: [f'mice{m}_{j}' for m in (1, 2) for j in js]; make3(tag, rec(use + held)); names = rec(use); t = time.time()
    S = Solver([load(tag, r) for r in names], [(G, 4), (C1, 20)], extra=2748, ref=names.index('mice1_3'))
    for it in range(iters):
        S.step(); p, j = S.links(); tr = p[:4 * G]
        if it < 3 or it % 4 == 3: print(f'it {it+1} {time.time()-t:.0f}s claimed links p>.5 {int((p>.5).sum())} p>.9 {int((p>.9).sum())} p>.99 {int((p>.99).sum())} of ~15400 | after training trials p>.9 {int((tr>.9).sum())} | expected right {float(p.sum()):.0f}', flush=True)
    np.savez(OUT / f"links_{tag}_{''.join(use)}.npz", p=p.cpu().numpy(), j=j.cpu().numpy(), order=S.R[S.ref]['order'], ref=names[S.ref], names=names, match4=np.stack([(x['match'][0] if i != S.ref else torch.eye(4).expand(G, 4, 4)).cpu().numpy() for i, x in enumerate(S.R)]))
    if held:      # raw evidence of an unseen session, character pairs, all 16 trial combinations
        a = torch.arange(len(p), device=dev); gi, gj = (torch.where(q < 4 * G, q // 4, G + (q - 4 * G) // 20) for q in (a, j)); k = (gi < G) & (gj < G)
        for r in rec(held):
            x = load(tag, r); H = Solver([x], [(G, 4), (C1, 20)], extra=2748); c0 = [c for c in H.chunks if c[0] == 0]; E = torch.cat([H.like(x, c)[:, :4 * G].reshape(-1, 4, G, 4).mean((1, 3)) for c in c0]).log(); del H
            for lo, hi in ((.99, 2), (.9, .99), (.5, .9), (.2, .5)):
                q = k & (p >= lo) & (p < hi); i, h = gi[q], gj[q]
                if len(i): e = E[i, h]; print(f'  {r} p {lo}-{min(hi,1)} n={len(i)} evidence {float(e.mean()):+.2f} reversed {float(E[h,i].mean()):+.2f} chance {float(E.mean()):+.2f} | percentile {100*float((E[i] < e[:,None]).float().mean()):.1f}, above 99th {100*float(((E[i] < e[:,None]).float().mean(1)>.99).float().mean()):.0f}%', flush=True)
