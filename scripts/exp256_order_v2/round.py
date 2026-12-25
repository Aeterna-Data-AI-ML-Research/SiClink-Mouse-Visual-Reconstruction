"""EXP256: rebuild links with a trained score. usage: round.py score_tag out_tag iters use_sessions held_sessions"""
import sys, time; import numpy as np, torch
from em import R4, evidence, run, G, ROW, dev, OUT; from links import sink; from nce2 import towers2, Net2, glyph_feats
def report(pi, D, name):
    g = torch.randperm(G, device=dev); print(name)
    for lo, hi in ((.99, 2), (.9, .99), (.5, .9), (.2, .5)):
        i, j = torch.where((pi >= lo) & (pi < hi)); q = lambda x: f'{float(x.mean()):+.2f}'; rank = float((D[i] < D[i, j][:, None]).float().mean()) if len(i) else 0
        print(f'  p {lo:.2f}-{min(hi,1):.2f} n={len(i):5d} true direction {q(D[i,j])} | reversed {q(D[j,i])} | random partner {q(D[i,g[j]])} | percentile {100*rank:.1f}', flush=True)
def make(tag, recs):
    gf = glyph_feats(); nets = {}
    for r in recs:
        p = OUT / f'tw{tag}_{r}.npz'
        if p.exists(): continue
        m, j = r.split('_')
        if m not in nets:
            nets[m] = Net2(134 if m == 'mice1' else 78).to(dev); nets[m].load_state_dict(torch.load(OUT / f'nce2_{tag}_{m}.pt', map_location=dev))
        q, a, b = towers2(m, int(j), nets[m], gf); u, v = sink(a, b); np.savez(p, a=a.cpu().numpy(), b=b.cpu().numpy(), u=u.cpu().numpy(), v=v.cpu().numpy(), label=q.label, kind=q.kind)
if __name__ == '__main__':
    tag, out, n, use, held = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','), sys.argv[5].split(',') if len(sys.argv) > 5 else []; t = time.time(); rec = lambda js: [f'mice{m}_{j}' for m in (1, 2) for j in js]; make(tag, rec(use + held)); flat = torch.full((G, G), ROW / G, device=dev); print(f'scores ready {time.time()-t:.0f}s', flush=True)
    if held:
        D = sum(evidence(R4(r, tag=tag), flat) for r in rec(held)).fill_diagonal_(0); old = torch.as_tensor(np.load(OUT / 'pi_no4.npy')).to(dev); report(old, D, 'links of the first round, judged with the new score on held-out sessions')
    pi, S = run([R4(r, tag=tag) for r in rec(use)], n); np.save(OUT / f'pi_{out}.npy', pi.cpu().numpy()); print(f'{time.time()-t:.0f}s')
    if held: report(pi, D, f'links of this round on held-out sessions {held}')
