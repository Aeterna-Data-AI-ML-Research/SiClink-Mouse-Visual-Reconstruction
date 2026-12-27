# EXP263: as job95.sh, but every hidden trial is scored at its true place(s) and at RANDOM open places instead of the 160 preselected ones: is the predicted difference between places real (dumpfit4.py)?
R=/workspace/few/full; cd $R/scripts/exp256_order_v2 || exit 1; export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - <<'E' || exit 1
from pathlib import Path
s = Path('arnet6d.py').read_text()
a = """                gap = np.load(OUT / f"gaps_{opt['gaps']}_{mo.m}_{j}.npz")['gap'].astype(int)"""
assert s.count(a) == 1
i = s.index(a); e = s.index('\n', i)
b = '''
                op_ = np.load(OUT / f"gaps_{opt['gaps']}_{mo.m}_{j}.npz")['open'].astype(int)
                r_ = np.random.default_rng(100 + j).choice(op_, gap.shape)
                keep_ = np.zeros(gap.shape, bool)
                keep_[G:] = (gap[G:] % G) == np.asarray(mo.hid[j])[:, None]
                gap = np.where(keep_, gap, r_)
                gap = gap[G - 5:] if False else gap'''
Path('arnet6r.py').write_text(s[:e] + b + s[e:])
E
sc() { m=$1; t=$2; f=$3; shift 3; python -u arnet6r.py $m p2 g3h $t gaps=p2 prom=b13 fill=.25 img=1 cross=1 bins=50 own=1 rec=1 seq=16 udrop=.05 load=1 from=$f "$@" > /workspace/siclink/out/$t.log 2>&1 || echo "$t FAILED $(tail -n 3 /workspace/siclink/out/$t.log | cut -c1-300)"; }
(sc mice2 k8fr k8f seed=41) & (sc mice2 k9fr k9f seed=42 rev=1) & wait
python -u dumpfit4.py ../../runs/exp256_order_v2 k8fr,k9fr 2>&1 | tail -n 40
echo finished
