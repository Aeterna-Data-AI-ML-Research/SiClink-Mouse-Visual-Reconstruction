#!/bin/bash
# EXP262: puts what the Task 3 tests need on a rented machine (folder /workspace/few, as on the first one).      usage: t3up.sh out_dir [more]
# more = also the files of the full mouse 2 rehearsal (gaps, passes, scores of the eight networks of the decode f4)
W=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; Q=$W/runs/exp256_order_v2; A=$(cat "$1/address") || exit 1; S=${A% *}; R=${A##* }
F=/workspace/few/full
$S $R "mkdir -p $F/runs/exp256_order_v2 $F/runs/exp259_overnight $F/scripts/exp256_order_v2 $F/scripts/exp252_neuroclip_t3; python -c 'import scipy' 2> /dev/null || python -m pip install -q --break-system-packages scipy 2>&1 | tail -n 1"
rsync -a --exclude __pycache__ --exclude "._*" -e "$S" $W/scripts/exp256_order_v2/*.py $R:$F/scripts/exp256_order_v2/ &
rsync -a --exclude __pycache__ --exclude "._*" -e "$S" $W/scripts/exp252_neuroclip_t3/*.py $R:$F/scripts/exp252_neuroclip_t3/ &
rsync -a -e "$S" $Q/joint_t1.npz $Q/joint_g3h.npz $Q/passes_p2_mice1.npz $Q/passes_p2_mice2.npz $Q/groups_mice1_5.npz $Q/groups_mice2_5_n2.npz $Q/t2_ad_mice1.npz $Q/t2_ad_mice2.npz $R:$F/runs/exp256_order_v2/ &
rsync -a -e "$S" $Q/ev_mice1_?.npz $R:$F/runs/exp256_order_v2/ &
rsync -a -e "$S" $Q/ev_mice2_?.npz $R:$F/runs/exp256_order_v2/ &
rsync -a -e "$S" $W/runs/exp259_overnight/crosspred.npz $R:$F/runs/exp259_overnight/ &
rsync -a -e "$S" $W/scripts/exp262_new/few.py $W/scripts/exp256_order_v2/arnet8.py $R:/workspace/few/ &
wait
if [ -n "$2" ]; then
  rsync -a -e "$S" $Q/gaps_p2_mice2_?.npz $Q/gaps_b13_mice2_?.npz $Q/passes_t2_mice2.npz $R:$F/runs/exp256_order_v2/ &
  rsync -a -e "$S" $Q/argap_cf0P_mice2.npz $Q/argap_crfP_mice2.npz $Q/argap_cf2P_mice2.npz $Q/argap_crf2P_mice2.npz $R:$F/runs/exp256_order_v2/ &
  rsync -a -e "$S" $Q/argap_gf0_mice2.npz $Q/argap_grf_mice2.npz $Q/argap_k8f_mice2.npz $Q/argap_k9f_mice2.npz $R:$F/runs/exp256_order_v2/ &
  wait
fi
$S $R "ls $F/runs/exp256_order_v2 | wc -l; du -sh $F | cut -f1; cd /workspace/few && [ -d mouse2 ] || python -u few.py prep /workspace/few 2>&1 | tail -n 5"
