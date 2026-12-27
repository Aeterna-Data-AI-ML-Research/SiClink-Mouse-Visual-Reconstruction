# EXP262: how much can one trial tell at all? The trained network of job82 invents the hidden trials itself (spikes drawn bin by bin from its own rates, at the true place), and then decodes them exactly like the real ones.
# Invented trials named right much more often than real ones: the network's rates are still wrong, better networks can help. The same share: the trial itself is the limit.
R=/workspace/few; cd $R; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - <<'P'
from pathlib import Path
for v in ('all134', 'mouse2'):
    d = Path(f'/workspace/few/{v}/scripts/exp256_order_v2')
    s = (d / 'arnet7.py').read_text()
    a = "out[f'gap{j}'], out[f'true{j}'] = free, mo.hid[j][::2]\n"
    assert s.count(a) == 1 and s.count("res=0, place=0)") == 1
    s = s.replace("res=0, place=0)", "res=0, place=0, sim=0)")
    s = s.replace(a, a + """                if int(opt['sim']):
                    torch.manual_seed(int(opt['sim']))
                    h_ = mo.hid[j][::2]
                    po_ = np.load(OUT / f'passes_{name}_{mo.m}.npz')[f'post{j}'][h_, 3]
                    op_ = (x.at[:P * G].view(P, G)[:, torch.as_tensor(h_, device=dev)] < 0).T.cpu().numpy()        # the hidden trial sits at the likeliest pass of its character that is open
                    assert op_.any(1).all()
                    pas = np.where(op_, po_, -1).argmax(1)
                    tp = torch.as_tensor(pas * G + h_, device=dev)
                    print(f'{mo.m}_{j}: open passes per hidden character {op_.sum(1).mean():.2f}, likeliest pass is open {float((po_.argmax(1) == pas).mean()):.3f}', flush=True)
                    r_ = x.X.float().sqrt()
                    mu_, sd_ = r_.mean(0), r_.std((0, 1)).clamp_min(.05)
                    del r_
                    g_ = net.gap(*mo.conditions(x, tp))
                    Z_, N_ = torch.zeros(len(h_), B, mo.U, device=dev), torch.zeros(len(h_), B, mo.U, device=dev)
                    for b_ in range(B):
                        N_[:, b_] = torch.poisson((net(g_, Z_)[:, b_] + x.base[b_]).exp())
                        Z_[:, b_] = ((N_[:, b_].sqrt() - mu_[b_]) / sd_).clamp(-4, 6)
                    print(f'{mo.m}_{j}: spikes per trial real {float(x.X[rows].float().sum((1, 2)).mean()):.1f} +- {float(x.X[rows].float().sum((1, 2)).std()):.1f}, invented {float(N_.sum((1, 2)).mean()):.1f} +- {float(N_.sum((1, 2)).std()):.1f}; fit at the true place real {float(fit(x, rows, net(g_, x.Z[rows].float())).sum(1).mean()):.1f}', end=' ', flush=True)
                    x.X[rows], x.Z[rows] = N_.to(x.X.dtype), Z_.to(x.Z.dtype)
                    print(f'invented {float(fit(x, rows, net(g_, x.Z[rows].float())).sum(1).mean()):.1f} nats', flush=True)
""")
    (d / 'arnet7s.py').write_text(s)
P
one() { t=$1; f=$2; v=$3; m=$4; shift 4; cd $R/$v/scripts/exp256_order_v2; [ -f ../../runs/exp256_order_v2/arnet7_${f}_$m.pt ] || { echo "network $f missing"; ls ../../runs/exp256_order_v2 | head -n 40; return; }
  python -u arnet7s.py $m p2 g3h $t fill=0 img=1 cross=1 load=1 from=$f "$@" > $R/$t.log 2>&1 && { cp ../../runs/exp256_order_v2/argap_${t}_$m.npz $R/; echo "$t done"; grep invented $R/$t.log; } || echo "$t FAILED $(tail -n 1 $R/$t.log | cut -c1-200)"; }
mkdir -p old; mv argap_p[1-4]_*.npz argap_q[12]_*.npz old/ 2>/dev/null
one s2 p0 mouse2 mice2 sim=1; one s1 q0 all134 mice1 sim=1
cd $R; python -u few.py tags $R; echo finished
