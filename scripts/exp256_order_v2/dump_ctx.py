import re
s = open('ctxdec.py').read(); a = s.index("        if 'NETTEST' in"); b = s.index("        def parts(x, trials, pos, Wt, em):"); s = s[:a] + s[b:]
c = "        opt = torch.optim.LBFGS([w], max_iter=60"
assert s.count(c) == 1
s = s.replace(c, '''        if rnd == rounds - 1:
            E_ = {}
            it = 0
            for x in X:
                sel = torch.where((KK[0] == x.j - 1) & (KK[2] % 4 == 3) & (KK[2] < 4 * G))[0]
            np.savez(OUT / f'ctxdump_{m}.npz', XX=XX.half().cpu().numpy(), YY=YY.half().cpu().numpy(), FF=FF.cpu().numpy(), KK=KK.cpu().numpy(), lam=lam0)
            np.savez(OUT / f'ctxdumpQ_{m}.npz', **{f'q{i}': q.half().numpy() for i, q in enumerate(Q)}, sel=np.concatenate(SEL), pos=np.concatenate(POS), n=np.array([len(p) for p in POS]), tgt=np.array(tgt))
            break
''' + c)
s = s.replace("        Q, tgt = [], []\n", "        Q, tgt, SEL, POS = [], [], [], []\n").replace("                tgt.append(len(q))\n", "                tgt.append(len(q))\n                SEL.append(q.cpu().numpy())\n                POS.append(pos.cpu().numpy())\n")
open('ctxdump_run.py', 'w').write(s)
