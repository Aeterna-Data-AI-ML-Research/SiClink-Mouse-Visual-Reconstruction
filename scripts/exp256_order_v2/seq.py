"""EXP256: full sequence solver. State + links + unknown trials (Task 3, or a hidden training repeat as a dress rehearsal), no two-way loops.

usage: seq.py vec_tag mode iters [key=value ...]
  mode judge   training + Task 1 trials, mice1_4 left out as referee
  mode hidden  repeat 3 of every training character is unlabelled and decoded like Task 3; its true character is only used for the score
  mode test    all training repeats known, the unknown group is the real Task 3
options: wm wl gamma (state weights, reach), damp, ew (weight of the decoder scores), save=name, drop=rec,rec"""
import sys
import time
import numpy as np
import torch
from nce import OUT
from slots import dev, EPS, lse
from state import StateSolver, KS
from tok import G, C1, tokens

T3 = OUT.parent / 'exp252_neuroclip_t3'


class Seq(StateSolver):
    def probs(s, i, own=None):
        """link probabilities for rows i; a link and its reverse cannot both hold"""
        L = s.lam[i] + s.lu[i][:, None] + s.lv - np.log(s.L)
        P = (L if own is None else L - own).exp().clamp(max=1.)
        t = (s.lam[:, i].T + s.lu + s.lv[i][:, None] - np.log(s.L)).exp().clamp(max=.999)
        P = P * (1 - t) / (1 - t * P)
        return P / P.sum(1, keepdim=True).clamp_min(1.)

    def links(s):
        p, j = [], []
        for c in s.chunks:
            a, b = s.probs(s.rows(c)).max(1)
            p.append(a)
            j.append(b)
        return torch.cat(p), torch.cat(j)

    def step(s, damp=.4):
        N = s.N
        s.lam = None
        lam = torch.zeros(N, N, device=dev)
        UV = [s.uv(x) for x in s.R]
        on = [float(x['cl'].abs().sum()) > 0 and s.wl > 0 for x in s.R]
        for x, F, B, (xb, u, v), st in zip(s.R, s.F, s.B, UV, on):
            for c in s.chunks:
                i = s.rows(c)
                lam[i] += torch.log(s.right(s.left(F, c, s.like(x, c)), B) + EPS)
                if st:
                    lam[i] += s.link_state(x, u, v, i)
        lam.fill_diagonal_(-40)
        s.lam = lam
        bg = torch.tensor(float(np.log(s.Q0 + 1e-9)), device=dev)
        lv = s.lv if hasattr(s, 'lv') else torch.zeros(N, device=dev)
        for _ in range(12):
            lu = -torch.cat([torch.logaddexp(lse(lam[s.rows(c)] + lv, 1) - np.log(s.L), bg) for c in s.chunks])
            acc = bg.expand(N)
            for c in s.chunks:
                acc = torch.logaddexp(acc, lse(lam[s.rows(c)] + lu[s.rows(c)][:, None], 0) - np.log(s.L))
            lv = -acc
        s.lu, s.lv = lu, lv
        NF, NB = [], []
        for r, (x, F, B, (xb, u, v), st) in enumerate(zip(s.R, s.F, s.B, UV, on)):
            I = [torch.full((n, k, k), s.Q0 + 1e-6, device=dev) for n, k in s.bl]
            O = [y.clone() for y in I]
            f, bk, wf, wb = (torch.zeros_like(x[k]) for k in ('f', 'bk', 'wf', 'wb'))
            num, mass = torch.zeros(KS, device=dev), 0.
            for c in s.chunks:
                i = s.rows(c)
                E = s.like(x, c)
                X = s.left(F, c, E)
                own = torch.log(s.right(X, B) + EPS)
                if st:
                    own = own + s.link_state(x, u, v, i)
                P = s.probs(i, own)
                Y = s.right(E, B)
                q, a, b = c
                k = s.bl[q][1]
                O[q][a:b] += torch.bmm(P.reshape(b - a, k, N), Y.reshape(b - a, k, N).transpose(1, 2))
                for q2, ((n, k2), o) in enumerate(zip(s.bl, s.off)):
                    p, y = P[:, o:o + n * k2], X[:, o:o + n * k2]
                    I[q2] += (p.T @ y)[None] if n == 1 else torch.einsum('cga,cgb->gab', p.reshape(len(p), n, k2), y.reshape(len(p), n, k2))
                num += (u[i] * (P @ v)).sum(0)
                mass += float(P.sum())
                f[i] = P @ (xb + s.g * x['f'])
                wf[i] = P @ (1 + s.g * x['wf'])
                bk += P.T @ (xb[i] + s.g * x['bk'][i])
                wb += P.T @ (1 + s.g * x['wb'][i])
            x['f'], x['bk'], x['wf'], x['wb'] = f, bk, wf, wb
            x['cl'] = .5 * x['cl'] + .5 * (num / mass).clamp(0, .97)
            y = (f + bk) / (wf + wb + .5)
            y = y / y.std(0).clamp_min(1e-4)
            known = slice(0, s.off[-1] if x.get('em') is not None else N)
            x['cm'] = .5 * x['cm'] + .5 * (y[known] * xb[known]).mean(0).clamp(0, .95)
            if r == s.ref:
                s.honest = (y[known] * x['z'][known]).mean(0)
            cm = x['cm']
            d = 1 - cm**2
            fF, gB = [], []
            for q, ((n, k), o) in enumerate(zip(s.bl, s.off)):
                unknown = x.get('em') is not None and q == len(s.bl) - 1
                if r == s.ref and not unknown:
                    fF.append(F[q])
                    gB.append(B[q])
                    continue
                yy, zz = y[o:o + n * k].reshape(n, k, KS), x['z'][o:o + n * k].reshape(n, k, KS)
                e = s.prior[r][q] + s.wm * (torch.bmm(yy * (cm / d), zz.transpose(1, 2)) - .5 * ((zz**2) @ (cm**2 / d))[:, None])
                li, lo = torch.log(I[q]), torch.log(O[q])
                A = e + li + lo
                beta = torch.zeros_like(A[:, :1])
                for _ in range(25):
                    al = -lse(A + beta, 2)[:, :, None]
                    beta = -lse(A + al, 1)[:, None]
                mix = lambda new, old: torch.softmax((1 - damp) * torch.log_softmax(new, 2) + damp * torch.log(old + 1e-12), 2)
                fF.append(mix(e + li + beta, F[q]))
                gB.append(mix(e + lo + beta, B[q]))
                x['A'][q] = (1 - damp) * (A + al + beta).exp() + damp * x['A'][q]
                if unknown:
                    x['post'] = (A + al + beta).exp()[0]
            NF.append(fF)
            NB.append(gB)
        s.F, s.B = NF, NB

    def score(s):
        """share of unknown trials named correctly and information in bits, per recording"""
        o = []
        for x in s.R:
            if 'truth' in x and 'post' in x:
                P = x['post']  # [character, trial]
                t = x['truth']
                a = torch.arange(len(t), device=dev)
                o.append((float((P.argmax(0) == t).float().mean()), float(torch.log2((P / P.sum(0))[t, a].clamp_min(1e-9)).mean()) + np.log2(len(t))))
        return np.array(o)


def load_rec(tag, n, mode, ew=1.):
    m, j = n.split('_')
    z = np.load(OUT / f'tw{tag}_{n}.npz')
    t = tokens(m, int(j), z['label'], z['kind'])
    o = np.argsort(np.where(t < 0, 9999, t), kind='stable')
    tr, t1, t3 = o[:4 * G], o[4 * G:4 * G + 20 * C1], o[4 * G + 20 * C1:]
    x = {}
    if mode == 'hidden':
        hid = tr.reshape(G, 4)[:, 3]
        q = np.random.default_rng(int(j)).permutation(G)  # shuffle, so that nothing can depend on file order
        order = np.r_[tr.reshape(G, 4)[:, :3].reshape(-1), t1, hid[q]]
        P = np.load(T3 / f'post_f_all3_{m}_{int(j)-1}.npy').astype('f4')  # [trial of character g, character]
        x['em'] = torch.as_tensor(ew * np.log(P[q] + 1e-7).T)
        x['truth'] = torch.as_tensor(q, device=dev)
    elif mode == 'test':
        order = np.r_[tr, t1, t3]
        P = np.load(T3 / f'post_hown_{m}_{int(j)-1}.npy').astype('f4')  # [Task 3 trial in file order, character]
        x['em'] = torch.as_tensor(ew * np.log(P + 1e-7).T)
    else:
        order = np.r_[tr, t1]
    x.update(a=torch.as_tensor(z['a'][order]).to(dev), b=torch.as_tensor(z['b'][order]).to(dev), z=torch.as_tensor(z['z'][order][:, :KS]).to(dev), order=order)
    return x


if __name__ == '__main__':
    tag, mode, iters = sys.argv[1], sys.argv[2], int(sys.argv[3])
    opt = dict(a.split('=') for a in sys.argv[4:])
    num = lambda k, d: float(opt.get(k, d))
    drop = opt['drop'].split(',') if 'drop' in opt else (['mice1_4'] if mode == 'judge' else [])
    names = [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5) if f'mice{m}_{j}' not in drop]
    t = time.time()
    recs = [load_rec(tag, n, mode, num('ew', 1)) for n in names]
    blocks, extra = {'judge': ([(G, 4), (C1, 20)], 2748), 'hidden': ([(G, 3), (C1, 20), (1, G)], 2748), 'test': ([(G, 4), (C1, 20), (1, G)], 0)}[mode]
    S = Seq(recs, blocks, extra=extra, ref=names.index('mice1_3'), gamma=num('gamma', .85), wm=num('wm', .7), wl=num('wl', .7))
    J = None
    if mode == 'judge':
        from referee import Referee, to_characters
        J = Referee()
    if mode == 'hidden':
        base = [float((x['em'].argmax(0).to(dev) == x['truth']).float().mean()) for x in recs]
        print('decoder alone names', np.round(100 * np.array(base), 1), f'mean {100*np.mean(base):.2f}%', flush=True)
    for it in range(1, iters + 1):
        S.step(num('damp', .4))
        if it in (1, 2, 4, 6, 9, 12, 16, 20, 25, 30, 40, 50) or it == iters:
            p, j = S.report(t, it)
            if J is not None:
                print('    ', J(to_characters(S)), flush=True)
            if mode == 'hidden':
                q = S.score()
                print(f'     hidden trials named right: {np.round(100*q[:,0],1)} mean {100*q[:,0].mean():.2f}% | bits {np.round(q[:,1],2)} mean {q[:,1].mean():.3f}', flush=True)
            if 'save' in opt:
                np.savez(OUT / f"seq_{opt['save']}.npz", p=p.cpu().numpy(), j=j.cpu().numpy(), names=names, post=np.stack([x['post'].cpu().numpy().astype('f2') if 'post' in x else np.zeros(1, 'f2') for x in S.R]),
                         order=np.stack([x['order'] for x in S.R]), A4=np.stack([x['A'][0].cpu().numpy() for x in S.R]), A20=np.stack([x['A'][1].cpu().numpy() for x in S.R]))
