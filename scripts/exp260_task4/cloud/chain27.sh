#!/bin/bash
# EXP262, Dec 27: beliefs of the 300 real shapes with the large practice set at weight 1 per picture (r4), on the Mac (the test recordings never leave it); each belief goes to the second machine (cloud28), which draws at once.
W=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; C=$W/scripts/exp260_task4/cloud; U=/tmp/siclink262; T=/tmp/siclink260; P=/Users/mz/.venvs/siclink/bin/python; O1=$W/runs/exp262/cloud27; O2=$W/runs/exp262/cloud28
while pgrep -f "post.py mice1 r3" > /dev/null; do sleep 5; done
A=$(cat $O1/address); S=${A% *}; H=${A##* }; rsync -a -e "$S" $H:/tmp/siclink260/e_mice2_6_dnG3.npz $T/ || echo "no predictions for mouse 2"
send() { n=0; while [ ! -f $O2/address ] && [ $n -lt 120 ]; do sleep 5; n=$((n + 1)); done; B=$(cat $O2/address) || return 1; S2=${B% *}; H2=${B##* }; rsync -a -e "$S2" $1 $H2:/tmp/siclink260/ && bash $C/on.sh $O2 $2 | tail -n 1; }
send $T/states_r3_mice1.npz job129.sh
R=poolrr:_rrG:1,poolbd:_bdG3:1,poolnk:_nkG3:1,poolpr:_prG3:1,pooldn:_dnG3:1; cd $W/scripts/exp262_new || exit 1
nice -n 5 $P -B post.py mice1 r4 $(cat $U/w_n.txt) 3.5 .05 .3 big=_N2G norm=1 rare=$R lincheck=$U/up_bd > $U/post_r4_mice1.log 2>&1; grep -v inodes $U/post_r4_mice1.log | tail -n 1 | cut -c1-200; send $T/states_r4_mice1.npz job131.sh
nice -n 5 $P -B post.py mice2 r4 $(cat $U/w_n.txt) 3.5 .1 .7 big=_N2G norm=1 rare=$R lincheck=$U/up_bd > $U/post_r4_mice2.log 2>&1; grep -v inodes $U/post_r4_mice2.log | tail -n 1 | cut -c1-200; send $T/states_r4_mice2.npz job132.sh
date "+%H:%M"
