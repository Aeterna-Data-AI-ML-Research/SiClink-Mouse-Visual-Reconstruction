p='groups.py'; s=open(p).read()
s=s.replace("""        PP = Jt.sum(1).reshape(T, P)
""","""        PP = Jt.sum(1).reshape(T, P)
        Sn = Oc + Ic  # same belief without the drift evidence: the drift is learned from this one only, otherwise it confirms itself
        pn = torch.softmax(sum(Sn[:, :, k][:, :, PM[:, k]] for k in range(4)), 2)
        PN = torch.stack([torch.stack([(pn[:, :, PM[:, k] == p].sum(2) * Rc).sum(1) for p in range(P)], 1) for k in range(4)], 1).reshape(T, P)
        PN = PN / PN.sum(1, keepdim=True)
        del Sn, pn
""",1)
s=s.replace("s, wt = f != h, PP[f != h]","s, wt = f != h, (PN if 'co' in opt else PP)[f != h]",1)
s=s.replace("""                ll[f == h] = torch.log_softmax(q, 1)[f == h]
""","""                ll[f == h] = torch.log_softmax(q, 1)[f == h]
            if 'co' in opt:  # strength of the drift evidence: marginal likelihood of the neighbour evidence
                fit_ = [(float(torch.log((torch.softmax(ll * c, 1) * PN * P).sum(1)).mean()), c) for c in (0., .25, .5, .75, 1., 1.5, 2., 2.5, 3., 4., 5., 7., 10.)]
                c = max(fit_)[1]
                ll = torch.log_softmax(ll * c * float(opt['co']), 1)
                print(f'      drift strength {c}', end='')
""",1)
open(p,'w').write(s)
