"""makes scripts/exp256_order_v2/arnet8.py from arnet7.py (EXP262, December 26): spike history and a check of what real trials have that the network's own trials lack"""
D = '/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2/'
s = open(D + 'arnet7.py').read()


def r(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a)
    s = s.replace(a, b)


r('"""EXP262: arnet6.py with one addition.', '''"""EXP262: arnet7.py with additions (networks are still saved as arnet7_*.pt).
  hist=8             every unit's own spikes of the last 8 bins act on its rate (bursts, refractoriness), one weight per unit and lag
  coup=3             the spikes of all units in the last 3 bins act on every unit's rate, linear
  diag=1             hidden trials at their true place against trials the network invents itself (Poisson, bin by bin): what is left over, by bin, by unit, by trial
EXP262: arnet6.py with one addition.''')
r("res=0, place=0)", "res=0, place=0, hist=0, coup=0, diag=0)")
r("""    def __init__(s, front, trunk, kind='gru', rec=0):
        super().__init__()
        s.f, s.t, s.kind, s.rec = front, trunk, kind, rec
""", """    def __init__(s, front, trunk, kind='gru', rec=0, hist=0, coup=0):
        super().__init__()
        s.f, s.t, s.kind, s.rec, s.hist, s.coup = front, trunk, kind, rec, hist, coup
        U = front.out.out_features
        if hist:
            s.hs = nn.Parameter(torch.zeros(hist, U))
        if coup:
            s.cp = nn.Linear(coup * U, U, bias=False)
            nn.init.zeros_(s.cp.weight)
""")
r("+ own, last=L[:, -1])", "+ own, last=L[:, -1], past=L[:, -max(s.hist, s.coup, 1):])")
r("""        return (f.out(h) + f.late(t.late(torch.cat([h, e(g['r']), e(g['c']), n], 2))) + g['sk']).clamp(-5, 4)
""", """        o = f.out(h) + f.late(t.late(torch.cat([h, e(g['r']), e(g['c']), n], 2))) + g['sk']
        if s.hist or s.coup:
            k_ = g['past'].shape[1]
            H_ = torch.cat([g['past'].to(X.dtype), X], 1)
            if s.hist:
                o = o + sum(s.hs[k - 1] * H_[:, k_ - k:k_ - k + B] for k in range(1, s.hist + 1))
            if s.coup:
                o = o + s.cp(torch.cat([H_[:, k_ - k:k_ - k + B] for k in range(1, s.coup + 1)], 2))
        return o.clamp(-5, 4)
""")
r("trunk, opt['kind'], int(opt['rec'])).to(dev)", "trunk, opt['kind'], int(opt['rec']), int(opt['hist']), int(opt['coup'])).to(dev)")
r("""def main():
""", """def diagnose(mo, net, x, name, seed):
    \"\"\"1 = as a Poisson model with the network's rates expects. Squared rest over expected spikes: by bin and unit; all units of a bin together (above the first: units fluctuate together within a bin);
    a unit over the whole trial; all units over the whole trial; then the same unit 1, 2, 3, 5 bins apart (0 expected)\"\"\"
    h_ = mo.hid[x.j][::2]
    po_ = np.load(OUT / f'passes_{name}_{mo.m}.npz')[f'post{x.j}'][h_, 3]
    op_ = (x.at[:P * G].view(P, G)[:, torch.as_tensor(h_, device=dev)] < 0).T.cpu().numpy()
    tp = torch.as_tensor(np.where(op_, po_, -1).argmax(1) * G + h_, device=dev)
    rows = torch.as_tensor(4 * h_ + 3, device=dev)
    g_ = net.gap(*mo.conditions(x, tp))
    r_ = x.X.float().sqrt()
    mu_, sd_ = r_.mean(0), r_.std((0, 1)).clamp_min(.05)
    del r_
    torch.manual_seed(seed)
    Z_, N_ = torch.zeros(len(h_), B, mo.U, device=dev), torch.zeros(len(h_), B, mo.U, device=dev)
    for b_ in range(B):
        N_[:, b_] = torch.poisson((net(g_, Z_)[:, b_] + x.base[b_]).exp())
        Z_[:, b_] = ((N_[:, b_].sqrt() - mu_[b_]) / sd_).clamp(-4, 6)
    for what, N, Z in (('real', x.X[rows].float(), x.Z[rows].float()), ('invented', N_, Z_)):
        o_ = net(g_, Z)
        lam = (o_ + x.base).exp()
        d, t = (N - lam).double(), float(lam.sum())
        ac = [float((d[:, k:] * d[:, :-k]).sum() / (lam[:, k:] * lam[:, :-k]).sqrt().sum()) for k in (1, 2, 3, 5)]
        ll = float((N * o_ - x.base.exp() * (o_.exp() - 1)).sum((1, 2)).mean())
        print(f'{mo.m}_{x.j} {what:8s}: spikes {float(N.sum()) / len(N):.0f}, expected {t / len(N):.0f} | bin and unit {float((d**2).sum()) / t:.3f} | all units of a bin {float((d.sum(2)**2).sum()) / t:.3f} | unit over the trial {float((d.sum(1)**2).sum()) / t:.3f} | '
              f'all over the trial {float((d.sum((1, 2))**2).sum()) / t:.3f} | same unit 1, 2, 3, 5 bins apart {np.round(ac, 3).tolist()} | fit {ll:.1f} nats', flush=True)
        # in which directions across the units is the rest too large? eigenvalues of the covariance of the rest (1 = Poisson), per bin and summed over the trial; cos = likeness of the first direction to a gain common to all units
        for how, e_, w_ in (('bin', (d / lam.clamp_min(1e-3).sqrt()).flatten(0, 1), lam.mean((0, 1)).sqrt()), ('trial', d.sum(1) / lam.sum(1).clamp_min(1e-3).sqrt(), lam.sum(1).mean(0).sqrt())):
            ev_, vec_ = torch.linalg.eigh(e_.T @ e_ / len(e_))
            w_ = (w_ / w_.norm()).double()
            print(f'    {what:8s} {how:5s}: largest eigenvalues {np.round(ev_.flip(0)[:8].cpu().numpy(), 2).tolist()}, mean {float(ev_.mean()):.2f}, cos of the first three with a common gain {[round(abs(float(vec_[:, -k] @ w_)), 2) for k in (1, 2, 3)]}', flush=True)


def main():
""")
r("""            for x in mo.X[:4]:
                j = x.j
""", """            for x in mo.X[:4]:
                j = x.j
                if int(opt['diag']):
                    diagnose(mo, net, x, name, int(opt['diag']))
""")
r('''def fit(x, rows, o):
    """log likelihood of the trials by bin"""
    return (x.X[rows].float() * o - x.base.exp() * (o.exp() - 1)).sum(2)
''', '''LIK = dict(q.split('=') for q in sys.argv[5:]).get('lik', 'p')
CAP = float(dict(q.split('=') for q in sys.argv[5:]).get('cap', 0))
MASK = {int(a.split(':')[0]): [int(i) for i in a.split(':')[1].split('+')] for a in dict(q.split('=') for q in sys.argv[5:]).get('mask', '').split(',') if a}


def fit(x, rows, o):
    """log likelihood of the trials by bin.
    lik=p    Poisson, every unit and bin on its own
    lik=b10  all units of a bin share a gain that nobody knows: WHICH units fired counts fully (multinomial), HOW MANY spikes the bin has counts like a negative binomial with dispersion 10 (b0: not at all)
    lik=t10  the same with one gain for the whole trial"""
    N = x.X[rows].float()
    if CAP:
        N = N.clamp(max=CAP)                                # cap=2: a unit counts at most 2 spikes per bin (bursts of sparse units and artefacts)
    w = None
    if x.j in MASK:                                         # mask=4:23+56: these units of recording 4 do not count
        w = torch.ones(N.shape[2], device=N.device)
        w[MASK[x.j]] = 0
        N = N * w
    if LIK == 'p':
        v = N * o - x.base.exp() * (o.exp() - 1)
        return (v if w is None else v * w).sum(2)
    l, r = o + x.base, float(LIK[1:])
    if w is not None:
        l = l.masked_fill(w == 0, -30.)
    if LIK[0] == 'b':
        L_, n = torch.logsumexp(l, 2), N.sum(2)
        out = (N * l).sum(2) - n * L_
    else:
        L_, n = torch.logsumexp(l.flatten(1), 1), N.sum((1, 2))
        out = (N * l).sum(2) - N.sum(2) * L_[:, None]
    if r:
        m_ = torch.logaddexp(L_, torch.full_like(L_, math.log(r)))
        c = torch.lgamma(n + r) - torch.lgamma(n + 1) + r * (math.log(r) - m_) + n * (L_ - m_)
        out = out + (c if LIK[0] == 'b' else c[:, None] / B)
    return out
''')
r("res=0, place=0, hist=0, coup=0, diag=0)", "res=0, place=0, hist=0, coup=0, diag=0, lik='p', cap=0, mask='')")
open(D + 'arnet8.py', 'w').write(s)
print('arnet8.py written')
