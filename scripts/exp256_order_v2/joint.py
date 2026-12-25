"""EXP256: joint solver. Order inside the five passes + pass of every known trial + character and pass of every unknown trial (Task 3).

Extends passchain.py: the position a character leaves empty in a recording is filled by an unknown trial, with the decoder's scores as prior and the
rule that every character has one unknown trial per recording. All messages leave out the receiver's own contribution.

usage: joint.py vec_tag iterations save [key=value ...]
  hide=.2   dress rehearsal: repeat 3 of 20% of the characters is moved to the unknown trials (decoder scores from models trained on repeats 0-2);
            its true character is used only to print the score. hide=0 is the real run.
  em (1) weight of decoder scores   pw (1) drift   ew (1) fast evidence   damp (.4)   K (6) unknown trials kept per position
  rec=all|mice1|...   ctl=order (control: drift from wrong characters)"""
import sys
import time
import numpy as np
import torch
from passchain import load, G, P, PM, W4, EMPTY, OUT, dev

T3 = OUT.parent / 'exp252_neuroclip_t3'
N4 = 4 * G
EMP = torch.stack([(PM != p).all(1) for p in range(P)], 1).float().argmax(1)  # pass left empty by every arrangement


def prepare(tag, n, opt):
    x = load(tag, n, float(opt.get('pw', 1)), opt.get('ctl', ''), opt.get('prior', ''), float(opt.get('ew', 1)))
    m, j = n.split('_')
    frac, ew = float(opt.get('hide', 0)), float(opt.get('em', 1))
    em = torch.log(torch.as_tensor(np.load(T3 / f"post_{opt.get('test', 'hown')}_{m}_{int(j)-1}.npy").astype('f4'), device=dev) + 1e-7) * ew
    x['cap'], x['neutral'], x['llp'], x['em'] = torch.ones(G, device=dev), torch.zeros(G, device=dev), x['ll3'], em
    if frac:
        h = torch.as_tensor(np.sort(np.random.default_rng(10 * int(m[-1]) + int(j)).permutation(G)[:int(frac * G)]), device=dev)
        i = 4 * h + 3
        eh = torch.log(torch.as_tensor(np.load(T3 / f"post_{opt.get('held', 'f_all3')}_{m}_{int(j)-1}.npy", mmap_mode='r')[h.cpu().numpy()].astype('f4'), device=dev) + 1e-7) * ew
        for k in 'abuv':
            x[k] = torch.cat([x[k], x[k][i]])
            x[k][i] = 0
        x['llp'], x['em'] = torch.cat([x['llp'], x['ll'][h, 3]]), torch.cat([em, eh])
        x['ll'][h, 3] = 0
        x['cap'][h] += 1
        x['neutral'][h] = 1
        x['true'] = h
    x['T'] = len(x['em'])
    return x


class Joint:
    def __init__(s, recs, K=6, C=229, slack=2e-3, warm=None):
        s.R, s.K, s.slack = recs, K, slack
        s.ch = [slice(k, min(k + C, G)) for k in range(0, G, C)]
        z = torch.zeros(G, 4, P, device=dev)
        for x in recs:
            x['I'], x['O'] = z.clone(), z.clone()
            if warm is not None:
                r = list(warm['names']).index(x['name'])
                x['I'], x['O'] = torch.as_tensor(warm['I'][r], device=dev), torch.as_tensor(warm['O'][r], device=dev)
            x['em'] = x['em'].half()
            s.pool(x, None, None)
            torch.mps.empty_cache()

    # ---- who sits where, one recording ----
    def pool(s, x, O, I):
        """O, I: half precision log messages to the unknown trials [trial, character, pass]; not kept between rounds to save memory"""
        W = (x['em'].float()[:, :, None] + x['llp'][:, None]).contiguous()
        if O is not None:
            W += O
            W += I
        free = torch.full((G, P), 1 / P, device=dev) if 'free' not in x else x['free']
        lp = lambda f: torch.stack([torch.logsumexp(f(p), 0) for p in range(P)], 1)
        for rep in range(2):
            S = torch.full(W.shape[:2], -torch.inf, device=dev)
            for p in range(P):
                S = torch.logaddexp(S, W[:, :, p] + torch.log(free[:, p].clamp_min(1e-5)))
            ga = torch.zeros(G, device=dev)
            for _ in range(12):
                al = -torch.logsumexp(S + ga, 1)
                ga = torch.log(x['cap']) - torch.logsumexp(S + al[:, None], 0)
            R = (S + al[:, None] + ga).exp().clamp(max=1.)  # [unknown trial, character]
            cav = al[:, None] - torch.log((1 - R).clamp_min(1e-3))
            Z = lp(lambda p: W[:, :, p] + cav)
            ZF = Z if O is None else lp(lambda p: W[:, :, p] + cav - O[:, :, p])
            ZB = Z if O is None else lp(lambda p: W[:, :, p] + cav - I[:, :, p] - (0 if x.get('poolB') is None else x['poolB'][:, :, p]))
            s.marg(x, Z, ZF, ZB)
            free = x['free']
        x['R'] = R
        for name, own, occ in (('tF', O, 'F'), ('tB', I if x.get('poolB') is None else I + x['poolB'], 'B')):
            ww, ii = [], []
            for p in range(P):
                w, i = torch.softmax(W[:, :, p] + cav - (0 if own is None else own[:, :, p]), 0).topk(s.K, 0)
                ww.append(w.T)
                ii.append(i.T)
            room = (1 - x[occ].sum(1)).clamp(0, 1)
            x[name], x['w' + occ] = torch.stack(ii, 1), torch.stack(ww, 1) * room[:, :, None]  # [G, pass, K]
            x['m' + occ] = x[occ].sum(1) + x['w' + occ].sum(2)

    def marg(s, x, Z, ZF, ZB):
        ex = {'O': x['O'] + x.get('SF', 0.), 'I': x['I'] + x.get('SB', 0.)}  # slow activity (joint2.py)
        base = sum((x['ll'] + x['I'] + x['O'] + x.get('SJ', 0.))[:, k][:, PM[:, k]] for k in range(4))
        W = base + Z[:, EMP]
        nt = x['neutral'][:, None]
        for name, own, zz in (('F', 'O', ZF), ('B', 'I', ZB), ('post', None, Z)):
            out = torch.zeros(G, 4, P, device=dev)
            for p in range(P):
                t = torch.stack([torch.logsumexp(W[:, W4[k][p]], 1) - (ex[own][:, k, p] if own else 0) for k in range(4)] + [torch.logsumexp(W[:, EMPTY[p]], 1) - Z[:, p] + zz[:, p]], 1)
                out[:, :, p] = torch.softmax(t, 1)[:, :4]
            x[name] = out
        for name in ('F', 'B'):  # a hidden repeat leaves its position to the unknown trials
            x[name][:, 3] = x[name][:, 3] * (1 - nt)
        f = torch.stack([torch.logsumexp(base[:, EMPTY[p]], 1) for p in range(P)], 1)
        f = torch.softmax(f, 1)
        x['free'] = f + nt * x['post'][:, 3]

    # ---- evidence between trials ----
    def rows(s, x, c):
        i = slice(4 * c.start, 4 * c.stop)
        return (x['a'][i] @ x['b'].T + x['u'][i][:, None] + x['v']).clamp(-20, 14).exp().reshape(c.stop - c.start, 4, -1)

    def poolrows(s, x):
        return (x['a'][N4:] @ x['b'].T + x['u'][N4:, None] + x['v']).clamp(-20, 14).exp()

    def left(s, x, c, E, Ep):
        L = torch.bmm(E.transpose(1, 2), x['F'][c])
        for p in range(P):
            L[:, :, p] += torch.bmm(x['wF'][c][:, p][:, None], Ep[x['tF'][c][:, p].reshape(-1)].reshape(E.shape[0], s.K, -1))[:, 0]
        return L

    def evidence(s, x, c, L):
        n = len(L)
        q = (L[:, :N4].reshape(n, G, 4, P) * x['B']).sum(2)
        for p in range(P):
            q[:, :, p] += (L[:, N4 + x['tB'][:, p].reshape(-1), p].reshape(n, G, s.K) * x['wB'][:, p]).sum(2)
        return torch.log(q + 1 - x['mF'][c][:, None] * x['mB'] + 1e-6).permute(2, 0, 1)

    def balance(s, lam, it=10):
        d = torch.arange(G, device=dev)
        lam[:, d, d] = -40
        bg = torch.tensor(float(np.log(s.slack)), device=dev)
        v = getattr(s, 'lv', torch.zeros(P, G, device=dev))
        u = torch.zeros(P, G, device=dev)
        for p in range(P):  # one pass at a time, to save memory
            for k in range(2 * it):
                if k == it:  # a link and its reverse cannot both hold
                    t = (lam[p] + u[p][:, None] + v[p] - np.log(G)).exp().clamp(max=.999).T
                    lam[p] += torch.log1p(-t)
                    del t
                u[p] = -torch.logaddexp(torch.logsumexp(lam[p] + v[p], 1) - np.log(G), bg)
                v[p] = -torch.logaddexp(torch.logsumexp(lam[p] + u[p][:, None], 0) - np.log(G), bg)
        s.lu, s.lv = u, v
        return lam

    def step(s, damp=.4):
        lam = torch.zeros(P, G, G, device=dev)
        for x in s.R:
            Ep = s.poolrows(x)
            for c in s.ch:
                lam[:, c] += s.evidence(x, c, s.left(x, c, s.rows(x, c), Ep))
        s.lam = s.balance(lam)
        for x in s.R:
            T, Ep = x['T'], s.poolrows(x)
            O, I, wt = torch.zeros(G, 4, P, device=dev), torch.zeros(G, 4, P, device=dev), torch.zeros(G, P, device=dev)
            Qa = torch.zeros(P, G, G, device=dev, dtype=torch.half) if hasattr(s, 'smooth') else None
            OP, IP = torch.zeros(T, G, P, device=dev, dtype=torch.half), torch.zeros(T, G, P, device=dev)
            for c in s.ch:
                n = c.stop - c.start
                E = s.rows(x, c)
                L = s.left(x, c, E, Ep)
                own = s.evidence(x, c, L)
                Q = (s.lam[:, c] - own + s.lu[:, c][:, :, None] + s.lv[:, None] - np.log(G)).exp()
                t = (Q / (Q.sum(2, keepdim=True) + s.slack)).permute(1, 2, 0)  # [row, G, pass]
                if Qa is not None:
                    Qa[:, c] = t.permute(2, 0, 1).half()
                Wc = torch.zeros(n, N4 + T, P, device=dev)
                Wc[:, :N4] = (t[:, :, None] * x['B']).reshape(n, N4, P)
                for p in range(P):
                    Wc[:, :, p].index_add_(1, N4 + x['tB'][:, p].reshape(-1), (t[:, :, p, None] * x['wB'][:, p]).reshape(n, -1))
                rest = (t * (1 - x['mB'])).sum(1) + s.slack
                O[c] = torch.bmm(E, Wc) + rest[:, None]
                OP[:, c] = torch.log((Ep @ Wc.permute(1, 0, 2).reshape(N4 + T, n * P)).reshape(T, n, P) + rest).half()
                rf = (t * (1 - x['mF'][c])[:, None]).sum(0)
                I += (L[:, :N4].reshape(n, G, 4, P) * t[:, :, None]).sum(0) + rf[:, None]
                for p in range(P):
                    IP[:, :, p] += L[:, N4:, p].T @ t[:, :, p] + rf[:, p]
                wt += t.sum(0)
            I = (I + s.slack) / (wt[:, None] + s.slack)
            IP = (IP + s.slack) / (wt + s.slack)
            x['O'] = damp * x['O'] + (1 - damp) * torch.log(O)
            x['I'] = damp * x['I'] + (1 - damp) * torch.log(I)
            IP = torch.log(IP).half()
            del Ep, E, L, Wc, own, Q, t
            if Qa is not None:
                s.smooth(x, Qa.float())
                del Qa
            s.pool(x, OP, IP)
            del OP, IP
            torch.mps.empty_cache()

    def links(s):
        return (s.lam + s.lu[:, :, None] + s.lv[:, None] - np.log(G)).exp()

    def report(s, it, t0):
        Q = s.links()
        p, j = Q.max(2)
        r = torch.arange(G, device=dev)
        loops = sum(int(((j[q][j[q]] == r) & (p[q] > .5)).sum()) for q in range(P))
        n3 = lambda x: x['R'][:G]
        print(f'it {it:2d} {time.time()-t0:4.0f}s links p>.5 {int((p > .5).sum())} p>.9 {int((p > .9).sum())} p>.99 {int((p > .99).sum())} of {P * G} | by pass (p>.9) {[int((q > .9).sum()) for q in p]} | expected right {float(p.sum()):.0f}'
              f' | loops {loops} | pass certainty {np.round([float(x["post"].amax(2).mean()) for x in s.R], 2)} | Task 3 certainty {np.round([float((n3(x) / n3(x).sum(1, keepdim=True)).amax(1).mean()) for x in s.R], 2)}', flush=True)
        if 'true' in s.R[0]:
            o = []
            for x in s.R:
                t, k = x['true'], torch.arange(len(x['true']), device=dev)
                q = x['R'][G:] / x['R'][G:].sum(1, keepdim=True)
                e = torch.softmax(x['em'][G:], 1)
                o.append([float((q.argmax(1) == t).float().mean()), float(torch.log2(q[k, t].clamp_min(1e-9)).mean()) + np.log2(G), float((e.argmax(1) == t).float().mean()), float(torch.log2(e[k, t]).mean()) + np.log2(G)])
            o = np.array(o)
            print(f'     hidden trials named right: decoder {100*o[:,2].mean():.1f}% ({o[:,3].mean():.2f} bits) -> with order {100*o[:,0].mean():.1f}% ({o[:,1].mean():.2f} bits) | by recording {np.round(100*o[:,0],1)}', flush=True)
        return p, j


def main(cls, extra=lambda x, tag, opt: None, **kw):
    tag, iters, save = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    opt = dict(a.split('=') for a in sys.argv[4:])
    allr = [f'mice{m}_{j}' for m in (1, 2) for j in range(1, 5)]
    w = opt.get('rec', 'all')
    names = allr if w == 'all' else [n for n in allr if n.startswith(w)] if ',' not in w else w.split(',')
    t0 = time.time()
    torch.manual_seed(0)
    R = [prepare(tag, n, opt) for n in names]
    for x in R:
        extra(x, tag, opt)
    S = cls(R, K=int(opt.get('K', 6)), warm=np.load(OUT / f"joint_{opt['warm']}.npz") if 'warm' in opt else None, **{k: type(v)(opt.get(k, v)) for k, v in kw.items()})
    for it in range(1, iters + 1):
        S.step(float(opt.get('damp', .4)))
        if it in (1, 2, 3, 5, 8, 11, 15, 20, 25, 30, 40, 50) or it == iters:
            p, j = S.report(it, t0)
            g = lambda k: np.stack([x[k].cpu().numpy() for x in S.R])
            np.savez(OUT / f'joint_{save}.npz', p=p.cpu().numpy(), j=j.cpu().numpy(), names=names, post=g('post'), I=g('I'), O=g('O'))
            for n, x in zip(names, S.R):
                np.save(OUT / f'joint_{save}_{n}.npy', x['R'].half().cpu().numpy())
    return S


if __name__ == '__main__':
    main(Joint)
