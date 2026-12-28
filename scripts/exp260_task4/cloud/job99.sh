# EXP262: the runs of job98.sh that did not fit into the memory next to another one, one after the other; then the comparison
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
while ps -eo args | grep -q "[j]ob98.sh"; do sleep 1; done
one() { set -- $1; m=$1; o=$2; t=$3; shift 3; [ -f $L/v_${o}_$m.npz ] && return; python mbr.py $m _XBN poolxbn $(cat $L/w_n3.txt) best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 rep=5 out=_$o "$@" > $L/draw16_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done"; } || echo "$o $m FAILED"; grep -h Error $L/draw16_${o}_$m.log | cut -c1-200; }
export -f one
printf '%s\n' "mice1 q0 2.5 imgw=p1_0" "mice1 q1 2.5 imgw=p1_1" "mice1 qb 2.5" "mice2 q0 1.5 imgw=p1_0" "mice2 q1 1.5 imgw=p1_1" "mice2 qb 1.5" | xargs -P 1 -I{} bash -c 'one "{}"'
cat > cmpq.py <<'E'
import sys
import numpy as np
L = '/workspace/siclink/out/'
h, a_, b_ = np.load(L + sys.argv[1]), sys.argv[2], sys.argv[3]
for m in ('mice1', 'mice2'):
    s = {o: np.load(f'{L}v_{o}_{m}.npz')['scores'][1] for o in (a_ + '0', a_ + '1', b_)}
    a = np.where(h == 0, s[a_ + '0'], s[a_ + '1']); d = a - s[b_]
    print(f"{m}: base {s[b_].mean():.2f}, learned prior {a.mean():.2f}, difference {d.mean():+.2f} +- {d.std() / len(d)**.5:.2f} (half 0 {d[h == 0].mean():+.2f}, half 1 {d[h == 1].mean():+.2f})")
E
cp $X/imgw_p1_half.npy $L/; python cmpq.py imgw_p1_half.npy q qb
echo finished
