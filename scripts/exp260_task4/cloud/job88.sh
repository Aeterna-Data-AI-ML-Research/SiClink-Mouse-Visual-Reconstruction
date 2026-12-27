# EXP262: Task 3. Real trials have fluctuations shared by all units (job87: spikes of a bin spread 2.5 times, of a trial 5 to 7 times as much as a Poisson model expects). arnet8.py lik=: a gain shared by the units that nobody knows.
# First the trained networks of job82 scored again with the new likelihood (no training), then networks trained with it. Scored as in few.py; p0 / q0 are the references.
R=/workspace/few; cd $R; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - <<'E'
from pathlib import Path
a = """gap = np.load(OUT / f"gaps_{opt['gaps']}_{mo.m}_{j}.npz")['gap'].astype(int)      # [trial, 160], Task 3 trials first, then the hidden ones\n"""
b = "rows = torch.as_tensor(np.r_[4 * G + np.arange(G), 4 * mo.hid[j] + 3].astype(int), device=dev)\n"
s = Path('/workspace/few/arnet8b.py').read_text()
assert s.count(a) == 1 and s.count(b) == 1 and s.count("np.repeat(LL[:, :, None] / 3, 3, 2)") == 1
s = s.replace(a, "free = np.flatnonzero(x.at.cpu().numpy() < 0)\n                gap = np.tile(free, (len(mo.hid[j][::2]), 1))                # every open place\n")
s = s.replace(b, "rows = torch.as_tensor(4 * mo.hid[j][::2] + 3, device=dev)\n                out[f'gap{j}'], out[f'true{j}'] = free, mo.hid[j][::2]\n")
s = s.replace("np.repeat(LL[:, :, None] / 3, 3, 2)", "LL")
for v in ('all134', 'mouse2'):
    Path(f'/workspace/few/{v}/scripts/exp256_order_v2/arnet8b.py').write_text(s)
E
again() { t=$1; f=$2; v=$3; m=$4; shift 4; [ -f $R/argap_${t}_$m.npz ] && return; cd $R/$v/scripts/exp256_order_v2; python -u arnet8b.py $m p2 g3h $t fill=0 img=1 cross=1 load=1 from=$f "$@" > $R/$t.log 2>&1 && cp ../../runs/exp256_order_v2/argap_${t}_$m.npz $R/ || echo "$t FAILED $(tail -n 1 $R/$t.log | cut -c1-200)"; }
one() { t=$1; v=$2; m=$3; shift 3; [ -f $R/argap_${t}_$m.npz ] && return; cd $R/$v/scripts/exp256_order_v2; python -u arnet8b.py $m p2 g3h $t fill=0 img=1 cross=1 epochs=8 "$@" > $R/$t.log 2>&1 && { cp ../../runs/exp256_order_v2/argap_${t}_$m.npz $R/; echo "$t done"; } || echo "$t FAILED $(tail -n 1 $R/$t.log | cut -c1-200)"; }
(for l in b0 b3 b10 b30; do again r$l p0 mouse2 mice2 lik=$l; done) & (for l in t0 t3 t10 t30; do again r$l p0 mouse2 mice2 lik=$l; done) & (for l in b0 b10 t0 t10; do again v$l q0 all134 mice1 lik=$l; done) & wait
cd $R; python -u few.py tags $R | grep -v "^p[1-8]\|^q[1-8]"; echo scored again
(one rnb10 mouse2 mice2 lik=b10; one rnb0 mouse2 mice2 lik=b0) & (one rnt10 mouse2 mice2 lik=t10; one vnb10 all134 mice1 lik=b10) & wait
cd $R; python -u few.py tags $R; echo finished
