# EXP262: official OCF with the learned prior over picture properties (priorfit.py), cross-fitted: _0 is judged on half 0, _1 on half 1; the base run is n3 (job79.sh), drawn again here with the same settings
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
one() { set -- $1; m=$1; o=$2; t=$3; shift 3; python mbr.py $m _XBN poolxbn $(cat $L/w_n3.txt) best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 rep=5 out=_$o "$@" > $L/draw16_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done"; } || echo "$o $m FAILED"; grep -h Error $L/draw16_${o}_$m.log; }
export -f one
printf '%s\n' "mice1 q0 2.5 imgw=p1_0" "mice2 q0 1.5 imgw=p1_0" "mice1 q1 2.5 imgw=p1_1" "mice2 q1 1.5 imgw=p1_1" "mice1 qb 2.5" "mice2 qb 1.5" | xargs -P 2 -I{} bash -c 'one "{}"'
cp $X/imgw_p1_half.npy $X/imgw_p1_all.npy $L/
python - <<'E'
import numpy as np
L = '/workspace/siclink/out/'
h = np.load(L + 'imgw_p1_half.npy')
for m in ('mice1', 'mice2'):
    s = {o: np.load(f'{L}v_{o}_{m}.npz')['scores'][1] for o in ('q0', 'q1', 'qb')}
    a = np.where(h == 0, s['q0'], s['q1']); d = a - s['qb']
    print(f"{m}: base {s['qb'].mean():.2f}, learned prior {a.mean():.2f}, difference {d.mean():+.2f} +- {d.std() / len(d)**.5:.2f} (half 0 {d[h == 0].mean():+.2f}, half 1 {d[h == 1].mean():+.2f})")
E
echo finished
