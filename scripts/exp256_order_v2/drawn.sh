# EXP259: draw the hidden trials of a rehearsal and score them with the official OCF (single character, generated image, and the gate between them)
# usage: drawn.sh rehearsal generator      e.g. drawn.sh b6 yn1h
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
$P -B imgs.py save $1 && (cd ../exp252_neuroclip_t3 && $P -u -B synth.py apply x$1 --v2 --ck $2) > $L/synth_$1.log 2>&1 || { tail -n 4 $L/synth_$1.log; exit 1; }
$P -B imgs.py score $1 x$1_sd0 | tee $L/imgs_$1.log
