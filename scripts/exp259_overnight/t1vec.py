"""EXP259: vectors of all Task 1 trials (and training trials as controls) from the neighbour networks of EXP256, which never trained on Task 1. CPU only.
score "trial j follows trial i" = a[i] @ b[j].     usage (from scripts/exp256_order_v2): t1vec.py mouse"""
import sys
sys.path.insert(0, '.')
m = sys.argv[1]
import torch
src = open('../exp257_t1_clean/t1order2.py').read().split("def table(")[0].replace('set_num_threads(3)', 'set_num_threads(4)')
exec(src)
D = OUT.parent / 'exp259_overnight'
for j in range(1, 5):
    f = D / f't1vec_{m}_{j}.npz'
    if f.exists():
        continue
    z = {}
    for k, n in ((1, 't1'), (0, 'tr')):
        a, b, lab_ = vec(m, j, dict(mice1='h2', mice2='r1')[m], k)
        z[f'a_{n}'], z[f'b_{n}'], z[f'lab_{n}'] = a.numpy().astype('f4'), b.numpy().astype('f4'), lab_
    np.savez(f, **z)
    print(m, j, {k: v.shape for k, v in z.items()}, flush=True)
