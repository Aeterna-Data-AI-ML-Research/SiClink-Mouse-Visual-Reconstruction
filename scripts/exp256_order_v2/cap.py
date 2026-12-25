p='groups.py'; s=open(p).read()
s=s.replace("""                c = max(fit_)[1]
""","""                claim = lambda q: float((torch.softmax(ll * q, 1) * torch.log_softmax(ll * q, 1)).sum(1).mean()) + np.log(P)
                c = max(fit_)[1]
                while claim(c) > float(opt.get('cap', 9)):  # labelled sessions of this mouse: a perfectly learned drift knows 0.3-0.6 nats
                    c *= .85
""",1)
s=s.replace("print(f'      drift strength {c}', end='')","print(f'      drift strength {c:.2f}', end='')\n                if trs:\n                    ll = torch.log_softmax(ll + ll_tr, 1)",1)
s=s.replace("        ll = torch.log_softmax((fq @ w[:-1] + w[-1]) * trs, 1)\n","        ll = torch.log_softmax((fq @ w[:-1] + w[-1]) * trs, 1)\n        ll_tr = ll\n",1)
open(p,'w').write(s)
