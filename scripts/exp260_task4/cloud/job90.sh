# EXP262: Task 3, bursts. Some units fire bursts no Poisson model expects (mouse 2, recording 4: unit 23 with 100 to 180 spikes in 5% of the trials, unit 56 with 60 spikes per trial that drops out; mouse 1: units 47, 3, 125 silent in 90% of trials).
# The trained networks of job82 scored again (no training): cap=n a unit counts at most n spikes per bin; mask= units left out; with and without the shared gain (lik=b10). p0 / q0 are the references.
R=/workspace/few; cd $R; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - <<'E'
from pathlib import Path
a = """gap = np.load(OUT / f"gaps_{opt['gaps']}_{mo.m}_{j}.npz")['gap'].astype(int)      # [trial, 160], Task 3 trials first, then the hidden ones\n"""
b = "rows = torch.as_tensor(np.r_[4 * G + np.arange(G), 4 * mo.hid[j] + 3].astype(int), device=dev)\n"
s = Path('/workspace/few/arnet8d.py').read_text()
assert s.count(a) == 1 and s.count(b) == 1 and s.count("np.repeat(LL[:, :, None] / 3, 3, 2)") == 1
s = s.replace(a, "free = np.flatnonzero(x.at.cpu().numpy() < 0)\n                gap = np.tile(free, (len(mo.hid[j][::2]), 1))                # every open place\n")
s = s.replace(b, "rows = torch.as_tensor(4 * mo.hid[j][::2] + 3, device=dev)\n                out[f'gap{j}'], out[f'true{j}'] = free, mo.hid[j][::2]\n")
s = s.replace("np.repeat(LL[:, :, None] / 3, 3, 2)", "LL")
for v in ('all134', 'mouse2'):
    Path(f'/workspace/few/{v}/scripts/exp256_order_v2/arnet8d.py').write_text(s)
E
again() { t=$1; f=$2; v=$3; m=$4; shift 4; [ -f $R/argap_${t}_$m.npz ] && return; cd $R/$v/scripts/exp256_order_v2; python -u arnet8d.py $m p2 g3h $t fill=0 img=1 cross=1 load=1 from=$f "$@" > $R/$t.log 2>&1 && cp ../../runs/exp256_order_v2/argap_${t}_$m.npz $R/ || echo "$t FAILED $(tail -n 1 $R/$t.log | cut -c1-200)"; }
mkdir -p old; mv argap_rt*_mice2.npz argap_vt*_mice1.npz argap_rb0_mice2.npz argap_rb3_mice2.npz argap_rb30_mice2.npz argap_vb0_mice1.npz argap_rnt10_mice2.npz argap_rnb0_mice2.npz old/ 2>/dev/null
(again rc1 p0 mouse2 mice2 cap=1; again rc2 p0 mouse2 mice2 cap=2; again rc3 p0 mouse2 mice2 cap=3) & (again rc2b p0 mouse2 mice2 cap=2 lik=b10; again rm p0 mouse2 mice2 mask=4:23+56; again rmb p0 mouse2 mice2 mask=4:23+56 lik=b10) & (again vc1 q0 all134 mice1 cap=1; again vc2 q0 all134 mice1 cap=2; again vc2b q0 all134 mice1 cap=2 lik=b10) & (again rm23 p0 mouse2 mice2 mask=4:23; again rc1b p0 mouse2 mice2 cap=1 lik=b10; again vc1b q0 all134 mice1 cap=1 lik=b10) & wait
cd $R; python -u few.py tags $R | grep -v "^p[1-7]\|^q[1-8]" | sed 's/ of 11.42//; s/ | 1100 hidden trials, [0-9]* open places//'; echo finished
