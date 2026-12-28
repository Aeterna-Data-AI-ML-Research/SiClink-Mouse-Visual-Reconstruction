# EXP263: how much of the repeatable response to the CHARACTER do the Task 3 networks predict? Every hidden rehearsal trial is scored at its TRUE place with its true character and with 159 random other characters at the SAME place
# (same neighbours, same state). The share that is real and the size of the predicted difference (dumpfit4.py) give the captured signal = share^2 x size, to be compared with captured.py (total 6.7 for mouse 2).
R=/workspace/few/full; cd $R/scripts/exp256_order_v2 || exit 1; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sed -i "s/dev = 'mps'/dev = 'cuda'/" nce.py
python - <<'E' || exit 1
from pathlib import Path
s = Path('arnet6.py').read_text()
a = "        g, pc, has = pos % G, C1.clamp_min(0) % G, (C1 >= 0)\n"
b = "                ug, inv = np.unique(gap, return_inverse=True)\n"
assert s.count(a) == 1 and s.count(b) == 1
new = '''                hid_ = np.asarray(mo.hid[j])
                tr_ = (gap[G:] % G) == hid_[:, None]
                ok_ = np.flatnonzero(tr_.any(1))
                pl_ = torch.as_tensor(gap[G:][ok_, tr_[ok_].argmax(1)], device=dev)
                ch_ = np.random.default_rng(200 + j).integers(0, G, (len(ok_), 160))
                ch_[:, 0] = hid_[ok_]
                ct_, rh_ = torch.as_tensor(ch_, device=dev), rows[G:][torch.as_tensor(ok_, device=dev)]
                DL, L2 = [], []
                for k in torch.arange(ch_.size, device=dev).split(1024):
                    i_ = k // 160
                    mo.swap = ct_.reshape(-1)[k]
                    o_ = net(net.gap(*mo.conditions(x, pl_[i_], nb=False)), x.Z[rh_[i_]].float())
                    mo.swap = None
                    L2.append(fit(x, rh_[i_], o_).sum(1).cpu())
                    l_ = (o_ + x.base).exp()
                    DL.append(l_.reshape(l_.shape[0], 5, l_.shape[1] // 5, l_.shape[2]).sum(2).half().cpu())
                Nh_ = x.X[rh_].float()
                np.savez(OUT / f'dump_{tag}_{mo.m}_{j}.npz', lam=torch.cat(DL).reshape(len(ok_), 160, 5, -1).numpy(), N=Nh_.reshape(Nh_.shape[0], 5, Nh_.shape[1] // 5, Nh_.shape[2]).sum(2).cpu().numpy(), ll=torch.cat(L2).reshape(-1, 160).numpy(), gap=ch_, hid=hid_[ok_])
                say(mo.m, j, 'swapped characters scored', len(ok_))
                continue
'''
s = s.replace(a, "        g, pc, has = (pos if getattr(s, 'swap', None) is None else s.swap) % G, C1.clamp_min(0) % G, (C1 >= 0)\n").replace(b, new + b)
Path('arnet6s.py').write_text(s)
E
sc() { m=$1; t=$2; f=$3; shift 3; python -u arnet6s.py $m p2 g3h $t gaps=p2 prom=b13 fill=.25 img=1 cross=1 bins=50 own=1 rec=1 seq=16 udrop=.05 load=1 from=$f "$@" > /workspace/siclink/out/$t.log 2>&1 || echo "$t FAILED $(tail -n 3 /workspace/siclink/out/$t.log | cut -c1-300)"; }
sc mice2 k8fs k8f seed=41; sc mice2 k9fs k9f seed=42 rev=1
ls ../../runs/exp256_order_v2 | grep dump_ | tr '\n' ' '
python -u dumpfit4.py ../../runs/exp256_order_v2 k8fs,k9fs 2>&1 | tail -n 40
echo finished
