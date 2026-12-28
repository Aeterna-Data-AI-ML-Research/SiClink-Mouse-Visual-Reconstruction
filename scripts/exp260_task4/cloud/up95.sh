# uploads what job93.sh / job95.sh need (mouse 2, rehearsal p2) and starts the job given.     usage: up95.sh out_dir job.sh
W=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; O=$1; Q=$W/runs/exp256_order_v2; A=$(cat $O/address) && S=${A% *} && R=${A##* } && F=/workspace/few/full
$S $R "mkdir -p $F/runs/exp256_order_v2 $F/runs/exp259_overnight $F/scripts/exp256_order_v2 $F/scripts/exp252_neuroclip_t3; python -c 'import scipy' 2> /dev/null || python -m pip install -q --break-system-packages scipy > /dev/null 2>&1"
rsync -a --exclude __pycache__ --exclude "._*" -e "$S" $W/scripts/exp256_order_v2/*.py $R:$F/scripts/exp256_order_v2/ &
rsync -a --exclude __pycache__ --exclude "._*" -e "$S" $W/scripts/exp252_neuroclip_t3/*.py $R:$F/scripts/exp252_neuroclip_t3/ &
rsync -a -e "$S" $Q/joint_t1.npz $Q/joint_g3h.npz $Q/passes_p2_mice2.npz $Q/groups_mice2_5_n2.npz $Q/t2_ad_mice2.npz $Q/gaps_p2_mice2_?.npz $Q/gaps_b13_mice2_?.npz $Q/arnet6_k8f_mice2.pt $Q/arnet6_k9f_mice2.pt $R:$F/runs/exp256_order_v2/ &
rsync -a -e "$S" $Q/ev_mice2_?.npz $R:$F/runs/exp256_order_v2/ &
rsync -a -e "$S" $W/runs/exp259_overnight/crosspred.npz $R:$F/runs/exp259_overnight/ &
wait; bash $W/scripts/exp260_task4/cloud/on.sh $O $2; date "+%H:%M"
