# EXP258: the real Task 3 decode with the spike-prediction networks. Same steps as the rehearsal (queue4.sh, arsweep.sh), all labels used, settings fixed there.
# Order g3r, boundary networks r2, Task 2 files as submitted. Finished parts are skipped. Never submits, never touches the submitted files (ctx_r2_*).
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
L=../../runs/exp256_order_v2; P=/Users/mz/.venvs/siclink/bin/python
say() { echo "[$(date +%H:%M)] $*"; }
net() {  # mouse, Task 2 suffix, tag, options
  m=$1; s=$2; t=$3; shift 3
  [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet.py $m r3 g3r $t gaps=r3 hide=0 s5=$s fill=.5 "$@" > $L/arnet_${t}_$m.log 2>&1 || { say "$t failed"; tail -n 5 $L/arnet_${t}_$m.log; exit 1; }
  say "$m $t: $(grep 'step' $L/arnet_${t}_$m.log | tail -n 1 | cut -c1-150)"
}
one() {  # mouse, Task 2 suffix, strength and network weight from the rehearsal, tags
  m=$1; s=$2; w=$3; tags=$4
  say "$m: decode"
  [ -f $L/neg_r3_${m}_4.npz ] || $P -u -B ctxdec7.py g3r 0 r3 $m net=r2 s5=$s rounds=2 gaps=1 neg=1 > $L/ctx_r3_$m.log 2>&1
  grep "Task 3 certainty\|Error" $L/ctx_r3_$m.log | tail -n 1
  [ -f $L/neg_r3_${m}_4.npz ] || { tail -n 6 $L/ctx_r3_$m.log; exit 1; }
  net $m "$s" Rs0 epochs=8
  net $m "$s" Rr0 epochs=8 rev=1
  if [ $m = mice2 ]; then
    net $m "$s" Rs1 epochs=16 seed=1
    net $m "$s" Rs2 epochs=14 seed=2 h=512 p=.35
  fi
  net $m "$s" Rf0 ft=1200 from=Rs0 neg=r3
  net $m "$s" Rrf ft=1200 from=Rr0 rev=1 neg=r3
  $P -B assign.py $m r3 $tags fixed=$w save=r4 || exit 1
  cp $L/passes_r3_$m.npz $L/passes_r4_$m.npz
}
one mice2 _n3 1.0,.19 Rs0,Rs1,Rs2,Rr0,Rf0,Rrf
one mice1 "" 1.05,.25 Rs0,Rr0,Rf0,Rrf
say "real decode finished"
$P -B - <<'E'
import numpy as np
O = '../../runs/exp256_order_v2/'
for m in ('mice1', 'mice2'):
    for j in range(1, 5):
        a, b = (np.load(f'{O}ctx_{n}_{m}_{j}.npy').astype('f4') for n in ('r2', 'r4'))
        assert a.shape == b.shape == (2748, 2748)
        s = a.max(1) > .9
        print(m, j, f'same first choice as the submitted answers {np.mean(a.argmax(1) == b.argmax(1)):.3f}, where those were certain {np.mean((a.argmax(1) == b.argmax(1))[s]):.3f}; certainty {a.max(1).mean():.3f} -> {b.max(1).mean():.3f}; different characters used {len(set(b.argmax(1)))}')
E
