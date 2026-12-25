"""What would held-out evidence look like for links that are certainly right? Uses trials cut at 160 ms: the two halves are a known link.
Session 4 of both mice, pooled over 4 x 4 candidate pairs exactly like real links. usage: calib.py score_tag"""
import sys; import numpy as np, torch
from nce import Rec, OUT, dev; from nce2 import Net2, glyph_feats, tail, head, G; from links import sink
tag = sys.argv[1]; gf = glyph_feats(); g = np.random.default_rng(0); D = 0; order = g.permutation(4 * G).reshape(G, 4)       # pseudo-character h = 4 random trials; the link g -> h is right through trial (g, 0) only
for m, U in (('mice1', 134), ('mice2', 78)):
    r = Rec(m, 4); net = Net2(U).to(dev); net.load_state_dict(torch.load(OUT / f'nce2_{tag}_{m}.pt', map_location=dev)); net.eval(); o = np.flatnonzero(r.kind == 0); o = o[np.argsort(r.label[o], kind='stable')]; oi = torch.as_tensor(o, device=dev); lab = torch.as_tensor(np.arange(4 * G) // 4, device=dev)
    with torch.no_grad():
        P = oi.split(2748); a = torch.cat([net.a(tail(r, i, 160.), gf[l]) for i, l in zip(P, lab.split(2748))]); b = torch.cat([net.b(*head(r, i, 160.), None, 0) for i in P])
    q = np.empty((G, 4), int); perm = g.permutation(G); q[:, 0] = perm * 4      # column group h: true partner is trial 0 of character perm[h]; the other three are fillers
    q[:, 1:] = (np.arange(G)[:, None] * 4 + [1, 2, 3])[g.permutation(G)]; b2 = b[torch.as_tensor(q.reshape(-1), device=dev)]
    v = torch.zeros(4 * G, device=dev)
    for _ in range(8): M = a @ b2.T; u = -torch.logsumexp(M + v, 1); v = -torch.logsumexp(M + u[:, None], 0)
    E = (a @ b2.T + u[:, None] + v + np.log(4 * G)).clamp(-15, 12).exp().reshape(G, 4, G, 4).mean((1, 3)); inv = torch.as_tensor(np.argsort(perm), device=dev); S = torch.log(E + 1e-6)[:, inv]; D = D + S      # now column h' = the group whose true predecessor is character h'
    t = S.diagonal(); print(m, f'known links: evidence {float(t.mean()):+.2f}, others {float(S.mean()):+.2f}, percentile {100*float((S < t[:, None]).float().mean()):.1f}')
t = D.diagonal(); pc = (D < t[:, None]).float().mean(1); print('both mice', f'known links {float(t.mean()):+.2f}, others {float(D.mean()):+.2f}, percentile {100*float(pc.mean()):.1f}; share above 99th {float((pc>.99).float().mean()):.3f}')
