# EXP262: weights of the further practice images, second part. z3: same total weight per sort as z1, but spread evenly over all images of the sort (kinds 2 and 5, both two halves: .225 each instead of 1 and .1; kinds 1 and 4: 1 and .05 stay, 4 are variants).
# z3 on real characters (5 repeats); z1, z2, z3 on simulated font characters, two halves (two sorts) and three parts, 20 repeats, the same shapes and noise
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
while ps -eo args | grep -q "[j]ob71.sh"; do sleep 3; done
python - <<'P' > $L/w_z3.txt
import numpy as np
n = np.bincount(np.load('/tmp/siclink260/poolxb.npz')['kind'], minlength=45)
w = np.array([float(x) for x in open('/workspace/siclink/out/w_z1.txt').read().split(',')])
w = np.r_[w, np.zeros(45 - len(w))]
w[2] = w[5] = (w[2] * n[2] + w[5] * n[5]) / (n[2] + n[5])
print(','.join(f'{v:.5f}'.rstrip('0').rstrip('.') for v in w))
P
cut -c1-200 $L/w_z3.txt
one() { set -- $1; m=$1; n=$2; o=$3; t=$4; shift 4; python mbr.py $m _XB poolxb $(cat $L/w_$n.txt) best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 out=_$o "$@" > $L/draw15_${o}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done"; grep -h Error $L/draw15_${o}_$m.log; }
export -f one
Q="rep=20 sim=80 simk=1,2,5,6 only=20"
printf '%s\n' "mice1 z3 z3 2.5 rep=5" "mice2 z3 z3 1.5 rep=5" "mice1 z1 s1 3.5 $Q" "mice2 z1 s1 2 $Q" "mice1 z2 s2 3.5 $Q" "mice2 z2 s2 2 $Q" "mice1 z3 s3 3.5 $Q" "mice2 z3 s3 2 $Q" | xargs -P 2 -I{} bash -c 'one "{}"'
echo finished
