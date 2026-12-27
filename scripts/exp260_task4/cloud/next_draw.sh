#!/bin/bash
# EXP262: everything for the next Task 4 drawing, in stages. NEEDS A NEW RUNPOD BUDGET FROM THE USER (stage rent spends money). Never submits, never pushes to Kaggle.
#   check    are all inputs here? (free, seconds)                          rent     start the machine (background task, at most 3 h, removes itself)
#   first    job118: predictions + the two open tests                      fetch    copy the predictions to the folder of the belief
#   belief   mouse [fix=1] [nk]   belief of the 300 real shapes, on the Mac only (about 13 min; the Task 4 test recordings never leave this computer)
#   draw     sends the two beliefs, job119 draws                           stop     results back, machine removed
#   nets     Task 3 (EXP264, Dec 27, 10:45): every network scores the unknown trials again with better neighbours (about 5 min on the machine)      decode   new Task 3 decodes f4y (mouse 2), f5y (mouse 1), on the Mac
# Rule for Task 3, fixed before the runs: mouse 2 uses f4y (rehearsal 9.186 -> 9.198 bits, official +.28 +- .23); mouse 1 uses f5y only if its rehearsal has more bits than 10.984, else f5w stays.
# Decision rules, fixed before the tests (Dec 27, 04:20): fix=1 only if "corrected 3.5" beats "old 3.5" by more than one standard error in the mean of both mice (job117 part); nk only if the new kinds gain more than one standard error in the mean of both mice.
W=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; C=$W/scripts/exp260_task4/cloud; O=$W/runs/exp262/cloud27; U=/tmp/siclink262; T=/tmp/siclink260; P=/Users/mz/.venvs/siclink/bin/python
case "$1" in
check) ok=1; for f in $U/up_bd/{b_img,b_mice1,b_mice2,f_mice1_6,f_mice2_6,linG_mice1,linG_mice2,lin_mice1,lin_mice2,oofu_mice1,oofu_mice2,poolbd,poolnk}.npz $U/up_bd/core_{g,u}{1,2,3,4}.pt $U/up_bd/{broadgpu,project300}.py $U/up_full/{b_img,b_mice1,b_mice2,full_mice1,full_mice2}.npz $U/up_full/fullgpu.py \
    $U/up_m/{d_mice1_6_f2,d_mice2_6_f2,e_mice1_6_AB,e_mice2_6_AB,f_mice1_6,f_mice2_6,oofg_mice1,oofg_mice2,pool}.npz $T/{poolxn,bigpooln,poolxv,bigpool,poolrr,poolbd,poolnk}.npz $T/e_mice{1,2}_6_{GXN,N2G,rrG,GXV}.npz $U/errfix_mice{1,2}.npz $U/clipfull_n2_mice{1,2}.pt $U/w_n.txt; do [ -s $f ] || { echo "MISSING $f"; ok=0; }; done
  for m in 1 2; do $P -I -c "import numpy as np; z=np.load('$U/up_m/f_mice${m}_6.npz'); assert not z['te'].any(); print('mouse $m: the test recordings in the upload are zeros')" || ok=0; done; for j in job118 job119 keep on wait; do bash -n $C/$j.sh || ok=0; done; [ $ok = 1 ] && echo "all inputs present";;
rent)  mkdir -p $U/up_next/full $O; ln -f $U/up_bd/* $U/up_next/ 2> /dev/null; ln -f $U/up_full/* $U/up_next/full/; bash $C/keep.sh 3 $U/up_next $O;;
first) bash $C/on.sh $O job118.sh && bash $C/wait.sh $O job118;;
fetch) for m in mice1 mice2; do cp $O/e_${m}_6_{bdG3,nkG3}.npz $T/ || exit 1; done; ls -la $T/e_mice?_6_{bdG3,nkG3}.npz;;
belief) m=$2; shift 2; w=".05 .3"; [ $m = mice2 ] && w=".1 .7"; R=poolrr:_rrG:1,poolbd:_bdG3:1; F=""; for a in "$@"; do [ $a = nk ] && R=$R,poolnk:_nkG3:1; [ $a = pr ] && R=$R,poolpr:_prG3:1; [ $a = fix=1 ] && F=fix=1; done
  cd $W/scripts/exp262_new && nice -n 3 $P -B post.py $m r2 $(cat $U/w_n.txt) 3.5 $w big=_N2G norm=1 rare=$R lincheck=$U/up_bd $F 2>&1 | tee $U/post_r2_$m.log | tail -n 3;;
nets)  bash $C/t3nets.sh $U/up_t3n $O && bash $C/on.sh $O job120.sh && bash $C/wait.sh $O job120 && cp $O/argap_*W_mice?.npz $W/runs/exp256_order_v2/;;
decode) cd $W/scripts/exp256_order_v2; export OMP_NUM_THREADS=3; T3="reh=p2 free=t2 cut=hmm gaps=q3 rfree=t3"; M1="ridge=.03 add=8c:0,1,2+9t:0,1+9:0,1"
  nice -n 3 $P -B assign6.py mice2 cf0W,crfW,cf2W,crf2W,gf0W,grfW,k8fW,k9fW $T3 quick=1 add=8c:0,1,2+8d:1,2+8h:1,2+F:1+G:1,2 real=Rcf0W,RcrfW,Rcf2W,Rcrf2W,Rgf0W,RgrfW,Rk8fW,Rk9fW save=f4y 2>&1 | grep "right 0\|real\|saved\|rror" | cut -c1-220
  nice -n 3 $P -B assign6.py mice1 cf0W,crfW,c0W,cr0W,k8fW,k9fW $T3 $M1 real=Rcf0W,RcrfW,Rc0W,Rcr0W,Rk8fW,Rk9fW save=f5y 2>&1 | grep "right 0\|real\|saved\|rror" | cut -c1-220;;
draw)  A=$(cat $O/address) || exit 1; S=${A% *}; H=${A##* }; rsync -a -e "$S" $U/up_m/{d_mice1_6_f2,d_mice2_6_f2,e_mice1_6_AB,e_mice2_6_AB,f_mice1_6,f_mice2_6,oofg_mice1,oofg_mice2,pool}.npz $T/states_r2_mice1.npz $T/states_r2_mice2.npz $H:/tmp/siclink260/ && bash $C/on.sh $O job119.sh && bash $C/wait.sh $O job119;;
stop)  touch $O/stop;;
*) sed -n 2,9p "$0";;
esac
