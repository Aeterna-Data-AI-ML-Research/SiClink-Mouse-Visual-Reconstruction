p='groups.py'; s=open(p).read()
s=s.replace("""        # ---- who sits at every position""","""        if js < 5 and 'names' in np.load(OUT / 'joint_t1.npz').files:  # rehearsal only: how much the drift evidence really knows
            if it == 0:
                JT = np.load(OUT / 'joint_t1.npz')
                tp = torch.as_tensor(JT['post'][[str(q) for q in JT['names']].index(f'{m}_{js}')][perm]).reshape(T, P).to(dev)
            nat = lambda L: float((tp * torch.log_softmax(L, 1)).sum(1).mean()) + np.log(P)
            print(f'      drift evidence {nat(ll):.3f} nats, claims {float((torch.softmax(ll, 1) * torch.log_softmax(ll, 1)).sum(1).mean()) + np.log(P):.3f}; pass belief {nat(torch.log(PP / PP.sum(1, keepdim=True) + 1e-4)):.3f} nats', flush=True)
        # ---- who sits at every position""",1)
open(p,'w').write(s)
