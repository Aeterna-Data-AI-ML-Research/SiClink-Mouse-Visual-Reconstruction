# EXP262: Task 3, what do real trials have that the network's own trials lack (arnet8.py diag=1), and does spike history close the gap (hist=, coup=)? Scored as in few.py: one first-stage network, 1,100 hidden trials against all open places.
# lines of the queue: tag folder mouse options. p0 / q0 (job82) are the references.
R=/workspace/few; cd $R; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - <<'E'
from pathlib import Path
a = """gap = np.load(OUT / f"gaps_{opt['gaps']}_{mo.m}_{j}.npz")['gap'].astype(int)      # [trial, 160], Task 3 trials first, then the hidden ones\n"""
b = "rows = torch.as_tensor(np.r_[4 * G + np.arange(G), 4 * mo.hid[j] + 3].astype(int), device=dev)\n"
s = Path('/workspace/few/arnet8.py').read_text()
assert s.count(a) == 1 and s.count(b) == 1 and s.count("np.repeat(LL[:, :, None] / 3, 3, 2)") == 1
s = s.replace(a, "free = np.flatnonzero(x.at.cpu().numpy() < 0)\n                gap = np.tile(free, (len(mo.hid[j][::2]), 1))                # every open place\n")
s = s.replace(b, "rows = torch.as_tensor(4 * mo.hid[j][::2] + 3, device=dev)\n                out[f'gap{j}'], out[f'true{j}'] = free, mo.hid[j][::2]\n")
s = s.replace("np.repeat(LL[:, :, None] / 3, 3, 2)", "LL")
for v in ('all134', 'mouse2'):
    Path(f'/workspace/few/{v}/scripts/exp256_order_v2/arnet8.py').write_text(s)
E
mkdir -p old; mv argap_s[12]_*.npz old/ 2>/dev/null
one() { t=$1; v=$2; m=$3; shift 3; [ -f $R/argap_${t}_$m.npz ] && return; cd $R/$v/scripts/exp256_order_v2; python -u arnet8.py $m p2 g3h $t fill=0 img=1 cross=1 epochs=8 diag=1 "$@" > $R/$t.log 2>&1 && { cp ../../runs/exp256_order_v2/argap_${t}_$m.npz $R/; echo "$t done"; } || echo "$t FAILED $(tail -n 1 $R/$t.log | cut -c1-200)"; }
old() { t=$1; f=$2; v=$3; m=$4; cd $R/$v/scripts/exp256_order_v2; python -u arnet8.py $m p2 g3h $t fill=0 img=1 cross=1 load=1 from=$f diag=1 > $R/$t.log 2>&1; grep "real\|invented" $R/$t.log | cut -c1-330; }
old d2 p0 mouse2 mice2; old d1 q0 all134 mice1
(one p5 mouse2 mice2 hist=8; one q5 all134 mice1 hist=8 coup=3) & (one p6 mouse2 mice2 hist=8 coup=3) & (one p7 mouse2 mice2 hist=8 coup=3 bins=50) & (one p8 mouse2 mice2 bins=50) & wait
for t in p5 p6 p7 p8 q5; do echo "== $t"; grep "real\|invented" $R/$t.log | cut -c1-330; grep "step" $R/$t.log | tail -n 1 | cut -c1-200; done
cd $R; python -u few.py tags $R; echo finished
