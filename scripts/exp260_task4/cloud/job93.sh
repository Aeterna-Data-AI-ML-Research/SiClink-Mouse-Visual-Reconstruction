# EXP263: Task 3, mouse 2, rehearsal p2. The stored networks k8f and k9f score the gaps again (no training) and write, for every hidden rehearsal trial and each of its 160 listed places,
# the spikes they predict per unit in five 50 ms parts (dump_*.npz). Then dumpfit.py fits readouts that know about swings shared by the units, on three recordings, and judges them on the fourth.
R=/workspace/few/full; cd $R/scripts/exp256_order_v2 || exit 1; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - <<'E' || exit 1
from pathlib import Path
s = Path('arnet6.py').read_text()
a = "                    LL.append(fit(x, t, net({a: b[g].float() for a, b in GP.items()}, x.Z[t].float())).sum(1).cpu())\n"
b = '''                    o_ = net({a: b[g].float() for a, b in GP.items()}, x.Z[t].float())
                    LL.append(fit(x, t, o_).sum(1).cpu())
                    kp_ = (k // gap.shape[1]) >= G
                    if kp_.any():
                        l_ = (o_ + x.base)[kp_].exp()
                        DL.append(l_.reshape(l_.shape[0], 5, l_.shape[1] // 5, l_.shape[2]).sum(2).half().cpu())
'''
c = "                for k in torch.arange(gap.size, device=dev).split(PART):\n"
d = "                LL = torch.cat(LL).reshape(gap.shape).numpy()\n"
e = '''                Nh_ = x.X[rows[G:]].float()
                np.savez(OUT / f'dump_{tag}_{mo.m}_{j}.npz', lam=torch.cat(DL).reshape(len(gap) - G, gap.shape[1], 5, -1).numpy(), N=Nh_.reshape(Nh_.shape[0], 5, Nh_.shape[1] // 5, Nh_.shape[2]).sum(2).cpu().numpy(),
                         ll=LL[G:], gap=gap[G:], hid=np.asarray(mo.hid[j]), prom=x.promoted[rows[G:]].cpu().numpy())
'''
assert s.count(a) == 1 and s.count(c) == 1 and s.count(d) == 1
Path('arnet6d.py').write_text(s.replace(a, b).replace(c, "                DL = []\n" + c).replace(d, d + e))
E
sc() { m=$1; t=$2; f=$3; shift 3; [ -f ../../runs/exp256_order_v2/dump_${t}_${m}_4.npz ] && return; python -u arnet6d.py $m p2 g3h $t gaps=p2 prom=b13 fill=.25 img=1 cross=1 bins=50 own=1 rec=1 seq=16 udrop=.05 load=1 from=$f "$@" > /workspace/siclink/out/$t.log 2>&1 || echo "$t FAILED $(tail -n 3 /workspace/siclink/out/$t.log | cut -c1-300)"; }
(sc mice2 k8fd k8f seed=41) & (sc mice2 k9fd k9f seed=42 rev=1) & wait
ls -la ../../runs/exp256_order_v2/ | grep dump_ | cut -c1-120
for t in k8fd k9fd; do python -u dumpfit.py $t 2>&1 | tail -n 40; done
echo finished
