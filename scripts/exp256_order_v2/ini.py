p='groups2.py'; s=open(p).read()
s=s.replace("""    Obs = Ibs = None
""","""    d0 = float(opt.get('d0', 0))  # label-free drift estimate (drift5.py) as a start and as an anchor
    if d0:
        l0 = np.load(OUT / f'drift5_{m}_{js}.npy')
        l0 = l0[perm] if js < 5 else l0
        l0 = torch.log_softmax(torch.as_tensor(l0, device=dev).float().reshape(T, P), 1)
        ll = l0.clone()
    Obs = Ibs = None
""",1)
s=s.replace("            ll = torch.log_softmax(new * c, 1)\n","            ll = torch.log_softmax(new * c + (d0 * l0 if d0 else 0), 1)\n",1)
open(p,'w').write(s)
