# EXP262: Task 3, in which directions across the units do real trials differ from what the network expects (arnet8.py diag=1 with eigenvalues)? Networks p0 / q0 of job82, no training.
R=/workspace/few; cd $R; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - <<'E'
from pathlib import Path
a = """gap = np.load(OUT / f"gaps_{opt['gaps']}_{mo.m}_{j}.npz")['gap'].astype(int)      # [trial, 160], Task 3 trials first, then the hidden ones\n"""
b = "rows = torch.as_tensor(np.r_[4 * G + np.arange(G), 4 * mo.hid[j] + 3].astype(int), device=dev)\n"
s = Path('/workspace/few/arnet8c.py').read_text()
assert s.count(a) == 1 and s.count(b) == 1 and s.count("np.repeat(LL[:, :, None] / 3, 3, 2)") == 1
s = s.replace(a, "free = np.flatnonzero(x.at.cpu().numpy() < 0)\n                gap = np.tile(free, (len(mo.hid[j][::2]), 1))                # every open place\n")
s = s.replace(b, "rows = torch.as_tensor(4 * mo.hid[j][::2] + 3, device=dev)\n                out[f'gap{j}'], out[f'true{j}'] = free, mo.hid[j][::2]\n")
s = s.replace("np.repeat(LL[:, :, None] / 3, 3, 2)", "LL")
for v in ('all134', 'mouse2'):
    Path(f'/workspace/few/{v}/scripts/exp256_order_v2/arnet8c.py').write_text(s)
E
old() { t=$1; f=$2; v=$3; m=$4; cd $R/$v/scripts/exp256_order_v2; python -u arnet8c.py $m p2 g3h $t fill=0 img=1 cross=1 load=1 from=$f diag=1 > $R/$t.log 2>&1; grep "real\|invented" $R/$t.log | grep -v "^mice.*invented" | cut -c1-330; }
old e2 p0 mouse2 mice2; old e1 q0 all134 mice1
echo finished
