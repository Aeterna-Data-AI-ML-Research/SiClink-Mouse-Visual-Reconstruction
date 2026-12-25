# EXP260, on the rented machine: compare fixes against overfitting of core.py, then the regression (ridge.py) on the features of each.
cd /workspace/siclink/scripts/exp260_task4 || exit 1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3; L=/workspace/siclink/out; mkdir -p $L
python -c "import torch,os;print(torch.__version__,torch.cuda.get_device_name(0),os.cpu_count(),'cpus')"; free -g | sed -n 2p
python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
python - <<'P'
import numpy as np
from pathlib import Path
for f in Path('/tmp/siclink260').glob('f_*.npz'):
    x = np.load(f)['tr']; x.dtype == 'f4' or np.savez(f, tr=x.astype('f4'))
P
cat > runs.txt <<'R'
s1 epochs=14
s2 epochs=48 wd6=1 resid6=0
s3 epochs=48 clean=1
s4 epochs=48 drop=.2
s5 epochs=48 clean=1 drop=.2 wd6=1 resid6=0
s6 epochs=24 clean=1 drop=.2 wd6=1 resid6=0 w6=.5
s7 epochs=48 clean=1 drop=.2 wd6=1 wd=.3
s8 epochs=90 clean=1 drop=.3 wd6=2 resid6=0
R
one() { t=$1; shift; [ -f $L/done_$t ] && return
  [ -f /tmp/siclink260/core_$t.pt ] || python -u core.py tag=$t "$@" > $L/core_$t.log 2>&1
  for m in mice1 mice2; do grep -q half $L/rg_${m}_$t.log 2> /dev/null || flock /tmp/rg.lock python rg.py $m $t $t _${t}m > $L/rg_${m}_$t.log 2>&1; done
  echo "$t $* :: $(grep averaged $L/core_$t.log | cut -c1-130) :: $(cat $L/rg_mice?_$t.log | grep half | tr '\n' ' ')"
  cp /tmp/siclink260/core_$t.pt $L/; touch $L/done_$t; }
export -f one; export L
xargs -P 4 -I{} bash -c 'one {}' < runs.txt
grep -l "Error" $L/*.log
