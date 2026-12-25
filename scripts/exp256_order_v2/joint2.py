"""EXP256: joint.py plus slow brain activity. Every recording carries hidden slow variables that drift along the order (first-order, persistence g, share s of the
measured direction). They are filtered from the left and from the right through the uncertain chain, and then speak twice:
  link:     does the state left of the link fit the state right of it?  (weight wl)
  position: does a trial fit the state around a position?               (weight wm)
usage as joint.py, with vectors from vec6.py; extra options wl (.5) wm (.7) dirs (10) sweeps (4)"""
import numpy as np
import torch
from passchain import G, P, OUT, dev
from joint import Joint, main, N4


def add_slow(x, tag, hide):
    z = np.load(OUT / f"tw{tag}_{x['name']}.npz")
    kind, lab = z['kind'], z['label']
    i = np.where(kind == 0)[0]
    tr = i[np.argsort(lab[i], kind='stable')]
    q = torch.as_tensor(np.concatenate([z['z'][tr], z['z'][kind == 2]])).to(dev)
    if 'true' in x:
        q = torch.cat([q, q[4 * x['true'] + 3]])
        q[4 * x['true'] + 3] = 0
    x['z'] = q
    x['s'], x['g'] = (torch.as_tensor(z[k].astype('f4')).to(dev) for k in 'sg')


class Joint2(Joint):
    def __init__(s, recs, wl=.5, wm=.7, dirs=10, sweeps=4, **kw):
        s.wl, s.wm, s.sweeps = wl, wm, sweeps
        for x in recs:
            x['z'], x['s'], x['g'] = x['z'][:, :dirs], x['s'][:dirs], x['g'][:dirs]
            x['st'] = None
        super().__init__(recs, **kw)

    # ---- slow variables of one recording; Q [pass, G, G] leaves out what this recording says about the link ----
    def observe(s, x, occ):
        """what the (uncertain) occupant of every position says: precision and information, relative to the prior N(0, 1)"""
        z, w, t = x['z'], x['w' + occ], x['t' + occ]
        W = x[occ]
        zz = torch.einsum('gkp,gkd->gpd', W, z[:N4].reshape(G, 4, -1)) + (w[..., None] * z[N4 + t]).sum(2)
        w2 = (W**2).sum(1) + (w**2).sum(2)
        r = w2.clamp_min(1e-6)
        se = (x['s'] * r[..., None]).clamp(max=.95)
        return se / (1 - se), se.sqrt() * zz / r.sqrt()[..., None] / (1 - se)

    def move(s, m, V, Q, g):
        """prediction one step along Q [pass, from, to]: mixture over possible neighbours, unknown neighbour = prior"""
        q = Q / Q.sum(1, keepdim=True).clamp_min(1.)
        mm, VV = m.permute(1, 0, 2), V.permute(1, 0, 2)
        mu = g * torch.bmm(q.transpose(1, 2), mm)
        sec = torch.bmm(q.transpose(1, 2), 1 - g**2 + g**2 * (VV + mm**2)) + (1 - q.sum(1))[..., None].clamp_min(0)
        return mu.permute(1, 0, 2), (sec - mu**2).clamp(.03, 2.).permute(1, 0, 2)

    def smooth(s, x, Q):
        g = x['g']
        st = x['st'] or {}
        for side, occ, q in (('l', 'F', Q), ('r', 'B', Q.transpose(1, 2))):
            La, eta = s.observe(x, occ)
            mu, U = st.get(side + 'p', (torch.zeros_like(eta), torch.ones_like(eta)))
            for _ in range(s.sweeps):
                V = 1 / (1 / U + La)
                m = V * (mu / U + eta)
                mu, U = s.move(m, V, q, g)
            V = 1 / (1 / U + La)
            st[side + 'p'], st[side] = (mu, U), (V * (mu / U + eta), V)
        x['st'] = st

    def fit_trials(s, x, z, mu, U):
        """log-likelihood ratio of trials z [n, d] at positions with predicted state (mu, U) [G, pass, d] -> [n, G, pass]"""
        a, v = x['s'].sqrt() * mu, x['s'] * U + 1 - x['s']
        c = (-.5 * torch.log(v) - .5 * a**2 / v).sum(2)
        return (c.reshape(-1) + z @ (a / v).reshape(G * P, -1).T + z**2 @ (.5 - .5 / v).reshape(G * P, -1).T).reshape(len(z), G, P)

    def sides(s, x):
        (ml, Ul), (mr, Ur) = x['st']['lp'], x['st']['rp']
        U = 1 / (1 / Ul + 1 / Ur - 1).clamp_min(.4)
        U = U.clamp(.03, 2.)
        return (ml, Ul), (mr, Ur), (U * (ml / Ul + mr / Ur), U)

    def link_state(s, x, c):
        """[pass, row, G] log-likelihood ratio of a link from the state left of it and the state right of it"""
        (m1, V1), (m2, V2) = x['st']['l'], x['st']['r']
        g = x['g']
        out = []
        for p in range(P):
            mu, U = (g * m1[c][:, p])[:, None], (1 - g**2 + g**2 * V1[c][:, p])[:, None]
            La, et = (1 / V2[:, p] - 1).clamp_min(0), m2[:, p] / V2[:, p]
            q = -.5 * torch.log1p(U * La) + (et + mu / U)**2 / (2 * (La + 1 / U)) - mu**2 / (2 * U)
            out.append((q - (-.5 * torch.log1p(La) + et**2 / (2 * (La + 1)))).sum(2))
        return torch.stack(out)

    def evidence(s, x, c, L):
        e = super().evidence(x, c, L)
        return e + s.wl * s.link_state(x, c).clamp(-8, 8) if x['st'] is not None and s.wl else e

    # ---- the context joins the messages; left context belongs to I, right context to O, both together are not simply added ----
    def pool(s, x, O, I):
        x['SF'] = x['SB'] = x['SJ'] = 0.
        if x['st'] is not None and s.wm:
            z = x['z']
            l, r, b = s.sides(x)
            f = lambda q, zz: s.wm * s.fit_trials(x, zz, *q)
            z4 = z[:N4].reshape(G, 4, -1)

            def own(q):  # training trials against the five positions of their own character
                a, v = x['s'].sqrt() * q[0], x['s'] * q[1] + 1 - x['s']
                return s.wm * ((-.5 * torch.log(v) - .5 * a**2 / v).sum(2)[:, None] + torch.einsum('gkd,gpd->gkp', z4, a / v) + torch.einsum('gkd,gpd->gkp', z4**2, .5 - .5 / v))
            SL, SR, SJ = own(l), own(r), own(b)
            x['SJ'], x['SF'], x['SB'] = SJ, SJ - SL, SJ - SR
            del SL, SR, SJ
            if 'true' in x:
                for k in ('SJ', 'SF', 'SB'):
                    x[k][x['true'], 3] = 0
            SJ = f(b, z[N4:])
            O += (SJ - f(l, z[N4:])).half()       # own part of the right side: O + SJ - SL
            I += f(l, z[N4:]).half()              # together O + I = messages + SJ
            x['poolB'] = (SJ - f(r, z[N4:]) - f(l, z[N4:])).half()  # so that the left side's own part is I + poolB = messages + SJ - SR
        else:
            x['poolB'] = None
        super().pool(x, O, I)
        x['poolB'] = None


if __name__ == '__main__':
    main(Joint2, lambda x, tag, opt: add_slow(x, tag, opt), wl=.5, wm=.7, dirs=10, sweeps=4)
