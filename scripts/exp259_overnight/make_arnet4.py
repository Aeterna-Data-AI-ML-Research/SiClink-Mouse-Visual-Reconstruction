"""EXP259: writes exp256_order_v2/arnet4.py = arnet2.py + img=1: the network also gets the response to a character as predicted from its image (templ.py: this estimate captures 74% of the
true response of mouse 2, the average of the trials at most 54%). Ridge regression from the image embeddings and image-kernel components of t2_ad_{mouse}.npz (models that never saw repeat 3) to the
average response in steps of 10 ms, cross-fitted over characters: a character's own trials never enter its prediction."""
S = '../exp256_order_v2/'
s = open(S + 'arnet2.py').read()


def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a)
    s = s.replace(a, b)


s = '"""Written by exp259_overnight/make_arnet4.py: arnet2.py + img=1 (response predicted from the image as a second input).\n' + s[s.index('\n') + 1:] if s.startswith('"""') else s
sub("        ker = torch.exp(-.5 * torch.arange(-3, 4, device=dev).float()**2)\n        s.ker = (ker / ker.sum())[None, None]\n",
    """        ker = torch.exp(-.5 * torch.arange(-3, 4, device=dev).float()**2)
        s.ker = (ker / ker.sum())[None, None]
        s.I = s.predicted() if int(opt['img']) else None

    def predicted(s):
        \"\"\"[character, B, unit] the usual response as the image alone predicts it, times two\"\"\"
        z = np.load(OUT / f't2_ad_{s.m}.npz')
        st = lambda A: (A - A.mean(0)) / A.std() / A.shape[1]**.5
        e_ = z['V'].shape[1] // int(z['nz'])            # one block per image model. Only blocks 1 and 2 (sd1_t1, sd0) never saw repeat 3; the others (full_*) did and must not be used
        F_ = np.c_[st(z['V'][:, e_:3 * e_].astype('f8')), st(z['k'].astype('f8'))]
        Y = s.mean.flatten(1).cpu().numpy().astype('f8')
        Y -= Y.mean(0)
        fold = np.random.default_rng(3).permutation(G) % 8
        A, C = F_.T @ F_, F_.T @ Y
        t, best = np.trace(A) / len(A), None
        for lam in (1., 3., 10., 30.):
            Q = np.zeros_like(Y)
            for f in range(8):
                q = fold == f
                Q[q] = F_[q] @ np.linalg.solve(A - F_[q].T @ F_[q] + lam * t * np.eye(len(A)), C - F_[q].T @ Y[q])
            e = ((Y - Q)**2).mean()
            if best is None or e < best[0]:
                best = e, lam, Q
        print(f'{s.m}: response predicted from the image, ridge {best[1]}, explains {1 - best[0] / (Y**2).mean():.4f} of the spread of the averages', flush=True)
        return s.smooth(torch.as_tensor(2 * best[2].astype('f4'), device=dev).view(G, B, s.U))
""")
sub("        return torch.cat([z(r2), z(r1)], 1), z(r3), x.slow[pos].float(), T, Q, fl, s.V[g], s.V[pc] * has[:, None]\n",
    """        if s.I is not None:
            T, Q = torch.cat([T, s.I[g]], 2), torch.cat([Q, s.I[pc] * has[:, None, None]], 2)
        return torch.cat([z(r2), z(r1)], 1), z(r3), x.slow[pos].float(), T, Q, fl, s.V[g], s.V[pc] * has[:, None]
""")
sub("    def __init__(s, U, h, e, p, dv):\n", "    def __init__(s, U, h, e, p, dv, img=0):\n")
sub("s.iL, s.iR, s.iX, s.iT, s.iP = (nn.Linear(U, e) for _ in range(5))", "s.iL, s.iR, s.iX, s.iT, s.iP = (nn.Linear(q * U, e) for q in (1, 1, 1, 1 + img, 1 + img))")
sub("s.skT, s.skP = nn.Parameter(torch.full((U,), .3)), nn.Parameter(torch.full((U,), .1))", "s.skT, s.skP = nn.Parameter(torch.full(((1 + img) * U,), .3)), nn.Parameter(torch.full(((1 + img) * U,), .1))")
sub("sk=T * f.skT + Q * f.skP + f.lin(slow)[:, None]", "sk=(T * f.skT + Q * f.skP).view(len(T), B, -1, L.shape[2]).sum(2) + f.lin(slow)[:, None]")
sub("Front(q.U, h, e, p, int(opt['shape']))", "Front(q.U, h, e, p, int(opt['shape']), int(opt['img']))")
sub("top=40, load=0)", "top=40, load=0, img=0)")
# half=0 or 1: the first stage learns from one half of the known trials, the second stage (from=TAG half=same) practises on the other half, which the network has not memorised
sub("load=0, img=0)", "load=0, img=0, half='', only3=0)\n    coin = lambda i, n: torch.as_tensor(np.random.default_rng(100 + i).random(n) < .5, device=dev)          # which half a trial of recording i belongs to")
sub("        split.append([d[:, pm[:1500]], d[:, pm[1500:]]])\n", """        a_, b_ = d[:, pm[:1500]], d[:, pm[1500:]]
        if opt['half'] != '':
            side = torch.zeros(b_.shape[1], dtype=torch.bool, device=dev)
            for i, x in enumerate(q.X):
                k = torch.where(b_[0] == i)[0]
                side[k] = coin(i, len(x.X))[x.at[b_[1, k]]]
            b_ = b_[:, side == bool(int(opt['half']))]
        split.append([a_, b_])
""")
sub("            pm[i] = pm[i][keep[pm[i]]]\n", """            if opt['half'] != '':
                keep = keep & (coin(i, len(mo.X[i].X))[NG[i]['t'].long()] != bool(int(opt['half'])))
            if int(opt['only3']):  # practise on repeat 3 only: the image models have not seen it, just as they have not seen the unknown trials
                keep = keep & (NG[i]['t'].long() < 4 * G) & (NG[i]['t'].long() % 4 == 3)
            pm[i] = pm[i][keep[pm[i]]]
""")
sub("            assert float(keep.float().mean()) > .9, 'the hard examples belong to another decode'\n", "            assert float(keep.float().mean()) > .9, 'the hard examples belong to another decode'\n")
s = s.replace("arnet2_{", "arnet4_{")
open(S + 'arnet4.py', 'w').write(s)
print('written')
