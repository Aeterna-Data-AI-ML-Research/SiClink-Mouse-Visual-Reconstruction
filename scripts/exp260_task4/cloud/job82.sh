# EXP262: the rest of the response at the same place in the other recordings as an input (arnet7.py), scored as in few.py.     lines of the queue: tag folder mouse options
R=/workspace/few; cd $R; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - <<'E'
from pathlib import Path
a = """gap = np.load(OUT / f"gaps_{opt['gaps']}_{mo.m}_{j}.npz")['gap'].astype(int)      # [trial, 160], Task 3 trials first, then the hidden ones\n"""
b = "rows = torch.as_tensor(np.r_[4 * G + np.arange(G), 4 * mo.hid[j] + 3].astype(int), device=dev)\n"
s = Path('/workspace/few/arnet7.py').read_text()
assert s.count(a) == 1 and s.count(b) == 1 and s.count("np.repeat(LL[:, :, None] / 3, 3, 2)") == 1
s = s.replace(a, "free = np.flatnonzero(x.at.cpu().numpy() < 0)\n                gap = np.tile(free, (len(mo.hid[j][::2]), 1))                # every open place\n")
s = s.replace(b, "rows = torch.as_tensor(4 * mo.hid[j][::2] + 3, device=dev)\n                out[f'gap{j}'], out[f'true{j}'] = free, mo.hid[j][::2]\n")
s = s.replace("np.repeat(LL[:, :, None] / 3, 3, 2)", "LL")
for v in ('all134', 'mouse2'):
    Path(f'/workspace/few/{v}/scripts/exp256_order_v2/arnet7.py').write_text(s)
E
one() { t=$1; v=$2; m=$3; shift 3; [ -f $R/argap_${t}_$m.npz ] && return; cd $R/$v/scripts/exp256_order_v2; python -u arnet7.py $m p2 g3h $t fill=0 img=1 cross=1 epochs=8 "$@" > $R/$t.log 2>&1 && { cp ../../runs/exp256_order_v2/argap_${t}_$m.npz $R/; echo "$t done"; } || echo "$t FAILED $(tail -n 1 $R/$t.log | cut -c1-200)"; }
(one p0 mouse2 mice2; one p3 mouse2 mice2 place=3) & (one p1 mouse2 mice2 place=1; one p4 mouse2 mice2 place=4) & (one p2 mouse2 mice2 place=2; one q2 all134 mice1 place=2) & (one q0 all134 mice1; one q1 all134 mice1 place=1) & wait
cd $R; python -u few.py tags $R; echo finished
