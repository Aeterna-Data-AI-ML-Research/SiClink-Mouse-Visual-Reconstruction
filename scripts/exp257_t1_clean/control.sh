# control runs in parallel: usage control.sh TAG options...
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6; T=$1; shift
for s in 1 2 3; do OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 /Users/mz/.venvs/siclink/bin/python -B scripts/exp257_t1_clean/gallery.py hide=40 seed=$s out=ctl_${T}_$s "$@" > runs/exp257_t1_clean/ctl_${T}_$s.log 2>&1 & done; wait
for s in 1 2 3; do grep "^round\|^swap\|Error" runs/exp257_t1_clean/ctl_${T}_$s.log | tail -n 2 | sed "s/np.float64//g" | cut -c1-230; done
