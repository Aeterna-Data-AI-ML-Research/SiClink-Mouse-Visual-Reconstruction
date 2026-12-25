# EXP259: the real Task 3 decode with the image-informed networks (arnet4.py img=1). Same steps and settings as the rehearsal (overnight4.sh, assign.py save=b6), all labels used.
# Decoder evidence and gap lists: r3 (made by real4.sh). Task 2 of mouse 2: the new answers (_q). Finished parts are skipped. Never submits, never touches ctx_r2_* (submitted) or ctx_r4_*.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
L=../../runs/exp256_order_v2; P=/Users/mz/.venvs/siclink/bin/python
say() { echo "[$(date +%H:%M)] $*"; }
net() {  # mouse, Task 2 suffix, tag, options
  m=$1; s=$2; t=$3; shift 3
  [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet4.py $m r3 g3r $t gaps=r3 hide=0 s5=$s fill=.5 img=1 "$@" > $L/arnet4_${t}_$m.log 2>&1 || { say "$t failed"; tail -n 5 $L/arnet4_${t}_$m.log | cut -c1-200; exit 1; }
  say "$m $t: $(grep 'step' $L/arnet4_${t}_$m.log | tail -n 1 | cut -c1-170)"
}
[ -f $L/groups_mice2_5_q.npz ] || { say "the new Task 2 answers are missing"; exit 1; }
net mice2 _q Ri0 epochs=8
net mice2 _q Rif0 ft=1200 from=Ri0 neg=r3
net mice2 _q Rir0 epochs=8 rev=1
net mice2 _q Rirf ft=1200 from=Rir0 rev=1 neg=r3
net mice2 _q Ri2 epochs=12 seed=2 h=512 p=.35
net mice2 _q Rif2 ft=1200 from=Ri2 neg=r3 seed=2 h=512 p=.35
$P -B assign.py mice2 r3 Ri0,Rif0,Rir0,Rirf,Ri2,Rif2 fixed=1.0,.2 save=r5 && cp $L/passes_r3_mice2.npz $L/passes_r5_mice2.npz
net mice1 "" Ri0 epochs=8
net mice1 "" Rif0 ft=1200 from=Ri0 neg=r3
net mice1 "" Rir0 epochs=8 rev=1
net mice1 "" Rirf ft=1200 from=Rir0 rev=1 neg=r3
$P -B assign.py mice1 r3 Ri0,Rif0,Rir0,Rirf fixed=1.05,.3 save=r5 && cp $L/passes_r3_mice1.npz $L/passes_r5_mice1.npz
say "real decode finished"
$P -B compare_real.py r2 r4 r5
