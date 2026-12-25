# EXP256: everything between the real decode and the notebook, in one go. Nothing here touches the network.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2; S=/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad
say() { echo "[$(date +%H:%M)] $*"; }
say "real decode, first round"
for try in 1 2; do bash gen.sh t1 0 r1 ,_n2 r1 g2r && break; say "attempt $try stopped"; done
[ -f $L/passes_r1_mice1.npz ] && [ -f $L/passes_r1_mice2.npz ] && [ -f $L/joint_g2r.npz ] || { say "first round incomplete"; exit 1; }

say "image generator on the rehearsal"
$P -B imgs.py save n1h && (cd ../exp252_neuroclip_t3 && $P -u -B synth.py train yn1h --v2 --steps 3000 && $P -u -B synth.py apply xn1h --v2 --ck yn1h) > $L/synth_n1h.log 2>&1
tail -n 3 $L/synth_n1h.log
$P -B imgs.py score n1h | tee $L/imgs_n1h.log

say "Task 2, mouse 2, with the refined order"
bash t2final.sh g2r t2a _n3 mice2
$P -u -B t2agree.py mice2 _n3 | cut -c1-200

T3=r1; CH=g2r
if [ "$(date +%H%M)" -lt 1710 ]; then
  say "real decode, second round"
  if bash gen.sh g2r 0 r2 ,_n3 r2 g3r; then T3=r2; CH=g3r; fi
else say "no time for the second round on the real data"; fi

echo "$T3 $CH" > $L/final_names.txt
say "finished: decode $T3, order $CH"
