"""EXP263: marks of the spike sorting program (missing or doubled spikes at the borders of its blocks), searched on the TRUE time line. blockmark.py (Dec 26) took equal trial lengths, but the starts jump by about 158 samples
at every cut stretch (cuthmm.py), which hides any mark narrower than that. Here: time of a stretch = D (regular, unknown, 15,000 to 15,030) or 14,842 samples (cut; Viterbi path of the hidden Markov model).
Border phase followed along the chain by a second Viterbi: may stay, move by one step, or by 158 samples (a cut too many or too few), each at a price. Known training trials only.
usage: holes.py mouse session [chain=longest] [block=60000,65600] [ctl=0] [plant=0]     plant=w: control, removes the spikes in w samples at borders of a made-up block clock -> must be found"""
import sys, time
import numpy as np, torch
sys.path.insert(0, '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp263_clock')
import cuthmm as H
t0 = time.time()
m, j = sys.argv[1], int(sys.argv[2])
opt = dict(block='60000,65600', ctl='0', plant='0', step='.25', dmin='15000', dmax='30', n='1'); opt.update(q.split('=') for q in sys.argv[3:])
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
G, S, BIN = H.G, H.S, 5
nm = f'{m}_{j}'
Q, La, L, pi, ev, o, h, K = H.place_prob(nm)
z = np.load(H.D_ + f'train/{m}/session{j}.npz')
tp, sp = z['trial_ptr'], z['spike_samples'].astype('i8')
post = H.J['post'][H.names.index(nm)]
ps, sure = post.argmax(2), post.max(2) > .9


def path(lv):
    """Viterbi: places where a cut stretch begins. lv: evidence along the chain (1 = unknown)"""
    T = len(lv); hz = np.zeros((2, S)); hz[:, 1::2] = h[:, 1:]
    lh, lg, lK = np.log(hz + 1e-12), np.log(1 - hz + 1e-12), np.log(K)
    V = np.zeros((2, S)); V[:, 0] = np.log(max(lv[0], 1e-9)); back = []
    le = np.log(np.maximum(lv, 1e-9)); V[:, 1] = le[0]
    for i in range(1, T):
        N, B_ = np.full((2, S), -1e18), np.zeros((2, S), 'i4')
        go = V + lg
        N[:, 1:] = go[:, :-1]; B_[:, 1:] = np.arange(S - 1) + S * np.arange(2)[:, None]
        w = go[:, S - 1] > N[:, S - 2]; N[w, S - 2] = go[w, S - 1]; B_[w, S - 2] = (S - 1) + S * np.arange(2)[w]
        new = V + lh; b = new.argmax(1); v = new.max(1)
        c = v[:, None] + lK; a = c.argmax(0)
        N[:, 0] = c.max(0); B_[:, 0] = a * S + b[a]
        N[:, :2] += le[i]
        V = N; back.append(B_)
    s = int(V.argmax()); out = []
    for i in range(T - 1, -1, -1):
        if s % S == 0: out.append(i)
        if i: s = int(back[i - 1].ravel()[s])
    return np.array(out[::-1])


chains = sorted(H.chains, key=lambda c: -len(c[1]))[:int(opt['n'])]
for p, q in chains:
    v = La[p, q]
    cut = path(np.where(np.isfinite(v), v, 1.))
    par = np.bincount(cut % 2, minlength=2)
    side = int(par.argmax()); d = np.diff(cut)
    print(f'{nm} chain of {len(q)} (pass {p}): {len(cut)} cut stretches, sides {par}, distances ' + ' '.join(f'{a}:{b}' for a, b in zip(*np.unique(d, return_counts=True)) if b > 1), flush=True)
    n = len(q); st = (np.arange(n) - side) // 2 + 1; second = (np.arange(n) - side) % 2            # stretch number and half of every place
    iscut = np.zeros(st.max() + 2, bool); iscut[(cut[cut % 2 == side] - side) // 2 + 1] = True
    at = np.full((5, G), -1)
    for k in range(4):
        c = np.flatnonzero(sure[:, k]); at[ps[c, k], c] = o[c, k]
    tr = at[p, q]; ok = np.flatnonzero(tr >= 0)
    pl = np.concatenate([np.full(tp[tr[i] + 1] - tp[tr[i]], i) for i in ok]); t = np.concatenate([sp[tp[tr[i]]:tp[tr[i] + 1]] for i in ok])
    r = np.random.default_rng(0)
    if opt['ctl'] == '1':
        pl = ok[r.permutation(len(ok))][np.searchsorted(ok, pl)]
    psth = np.bincount(t // 100, minlength=75) / len(ok) / 100                                  # spikes per sample
    def line(D):
        ln = np.where(iscut, 14842., D); a = np.r_[0, np.cumsum(ln)][:-1]
        return a[st] + second * ln[st] / 2
    if float(opt['plant']):
        A = line(15011.3); x = np.mod(A[pl] + t - 12345, 60000); keep = x >= float(opt['plant']); pl, t = pl[keep], t[keep]
        print(f'  planted: {(~keep).sum()} spikes removed')
    Pl, Tt = torch.as_tensor(pl, device=dev), torch.as_tensor(t.astype('f4'), device=dev)
    for B in map(int, opt['block'].split(',')):
        nb = B // BIN; res = []
        for D in np.arange(float(opt['dmin']), float(opt['dmin']) + float(opt['dmax']) + 1e-6, float(opt['step'])):
            A = line(D); b0 = (A // B).astype('i8'); f0 = (A - b0 * B)
            nB = int(b0.max()) + 2
            x = torch.as_tensor(f0.astype('f4'), device=dev)[Pl] + Tt
            over = (x >= B)
            ix = (torch.as_tensor(b0, device=dev)[Pl] + over) * nb + ((x - over * B) / BIN).long().clamp(0, nb - 1)
            C = torch.bincount(ix, minlength=nB * nb).float().reshape(nB, nb)
            # expected counts: the average response on the known trials
            g = np.arange(0, 7500, BIN); e_ = np.repeat(psth, 100 // BIN) * BIN
            pos = f0[ok][:, None] + g[None]; ov = pos >= B
            ie = ((b0[ok][:, None] + ov) * nb + ((pos - ov * B) // BIN)).ravel().astype('i8')
            E = torch.zeros(nB * nb, device=dev).scatter_add_(0, torch.as_tensor(ie, device=dev), torch.as_tensor(np.tile(e_, len(ok)).astype('f4'), device=dev)).reshape(nB, nb)
            for w in (1, 3, 6):
                wrap = lambda Y: torch.nn.functional.avg_pool1d(torch.cat([Y, Y[:, :w - 1]], 1)[:, None], w, 1)[:, 0] * w if w > 1 else Y
                c, e = wrap(C), wrap(E)
                for kind, f in (('hole', .1), ('peak', 3.)):
                    ll = c * float(np.log(f)) + (1 - f) * e
                    V = ll[0]
                    for b in range(1, nB):
                        s1 = torch.maximum(torch.roll(V, 1), torch.roll(V, -1)) - 3
                        s2 = torch.stack([torch.roll(V, i) for i in (31, 32, -31, -32)]).amax(0) - 7
                        V = torch.maximum(V, torch.maximum(s1, s2)) + ll[b]
                    res.append((V.amax(), D, w * BIN, kind))
        vals = torch.stack([a[0] for a in res]).cpu().numpy()
        for kind in ('hole', 'peak'):
            k = [i for i in range(len(res)) if res[i][3] == kind]; i = k[int(np.argmax(vals[k]))]
            print(f'  block {B}: best {kind} {vals[i]:.1f} nats at D {res[i][1]:.2f}, width {res[i][2]} samples; median over the lengths tried {np.median(vals[k]):.1f} | {time.time() - t0:.0f}s', flush=True)
