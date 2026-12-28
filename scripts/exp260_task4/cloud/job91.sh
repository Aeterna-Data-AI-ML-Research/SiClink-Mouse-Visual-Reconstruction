# EXP262: Task 3, does the likelihood with a gain shared by the units of a time bin (lik=b10, job88: +.2 bits for a single small network) also help the best networks of the decode (k8f, k9f of EXP261)
# and the whole set of eight? No training: the stored networks score the same gaps again. k8fp = the same with the old likelihood, must reproduce k8f.       mouse 2, rehearsal p2
R=/workspace/few/full; cd $R/scripts/exp256_order_v2; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - <<'E'
from pathlib import Path
s = Path('arnet6.py').read_text()
a = '''def fit(x, rows, o):
    """log likelihood of the trials by bin"""
    return (x.X[rows].float() * o - x.base.exp() * (o.exp() - 1)).sum(2)
'''
b = '''import math as _m
import sys as _s
LIK = dict(q.split('=') for q in _s.argv[5:]).get('lik', 'p')


def fit(x, rows, o):
    """log likelihood of the trials by bin; lik=bR: the units of a bin share an unknown gain (multinomial over the units, negative binomial with dispersion R for the number of spikes of the bin)"""
    N = x.X[rows].float()
    if LIK == 'p':
        return (N * o - x.base.exp() * (o.exp() - 1)).sum(2)
    l, r = o + x.base, float(LIK[1:])
    L_, n = torch.logsumexp(l, 2), N.sum(2)
    out = (N * l).sum(2) - n * L_
    if r:
        m_ = torch.logaddexp(L_, torch.full_like(L_, _m.log(r)))
        out = out + torch.lgamma(n + r) - torch.lgamma(n + 1) + r * (_m.log(r) - m_) + n * (L_ - m_)
    return out
'''
assert s.count(a) == 1 and s.count("own=0, res=0)") == 1
Path('arnet6b.py').write_text(s.replace(a, b).replace("own=0, res=0)", "own=0, res=0, lik='p')"))
E
sc() { m=$1; t=$2; f=$3; shift 3; [ -f ../../runs/exp256_order_v2/argap_${t}_$m.npz ] && return; python -u arnet6b.py $m p2 g3h $t gaps=p2 prom=b13 fill=.25 img=1 cross=1 bins=50 own=1 rec=1 seq=16 udrop=.05 load=1 from=$f "$@" > /workspace/few/$t.log 2>&1 || echo "$t FAILED $(tail -n 1 /workspace/few/$t.log | cut -c1-200)"; }
(sc mice2 k8fp k8f seed=41; sc mice2 k8fb k8f seed=41 lik=b10) & (sc mice2 k9fb k9f seed=42 rev=1 lik=b10; sc mice2 k8fc k8f seed=41 lik=b30) & wait
for t in k8f k8fp k8fb k8fc k9f k9fb; do python argapfuse.py mice2 p2 $t 2>&1 | grep "^mice2\|Error" | cut -c1-230; done
echo "== the eight as submitted"; python assign4.py mice2 cf0P,crfP,cf2P,crf2P,gf0,grf,k8f,k9f reh=p2 free=t2 2>&1 | tail -n 5 | cut -c1-300
echo "== k8f, k9f with the new likelihood"; python assign4.py mice2 cf0P,crfP,cf2P,crf2P,gf0,grf,k8fb,k9fb reh=p2 free=t2 2>&1 | tail -n 5 | cut -c1-300
echo "== ten: both kinds"; python assign4.py mice2 cf0P,crfP,cf2P,crf2P,gf0,grf,k8f,k9f,k8fb,k9fb reh=p2 free=t2 2>&1 | tail -n 5 | cut -c1-300
echo finished
