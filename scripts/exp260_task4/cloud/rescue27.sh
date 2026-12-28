#!/bin/bash
# Dec 27, 14:12: the external drive is gone. Save the results of both rented machines to the internal disk and start mouse 2's drawing with belief r5 on the second machine.
# usage: rescue.sh save | draw | look
K=$HOME/.runpod/ssh/runpodctl-ssh-key; U=/private/tmp/siclink262; T=/private/tmp/siclink260
O="-i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$U/kh -o ServerAliveInterval=20 -o ConnectTimeout=20"
S1="ssh -p 11982 $O"; H1=root@103.196.86.111; S3="ssh -p 42360 $O"; H3=root@81.27.69.180
case "$1" in
save) mkdir -p $U/save27 $U/save28
  rsync -a -e "$S1" --exclude "argap_*" --exclude "e_mice*" $H1:/workspace/siclink/out/ $U/save27/ && echo "machine 1 saved: $(ls $U/save27 | wc -l) files"
  rsync -a -e "$S3" $H3:/workspace/siclink/out/ $U/save28/ && echo "machine 2 saved: $(ls $U/save28 | wc -l) files"
  ls -la $U/save27/final_mice*.npz $U/save28/final_mice*.npz 2> /dev/null | cut -c24-120; tail -n 6 $U/save27/job135.log | cut -c1-300;;
draw) cat > $U/job136.sh <<'EOF'
# EXP262, Dec 27: drawing of mouse 2 with belief r5 (all added kinds at weight 4), as job132.sh otherwise
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4; cd /workspace/siclink/scripts/exp260_task4 || exit 1
python -u mbr.py mice2 _AB pool 1,1,1,.5,0,0,0,0,0,0 f2+best+draw7+draw8 temp=3.5 steps=300 n=16 lr=.4 full=1 fresh=10 rep=20 oof=oofg states=r5 test=1 out=_r > $L/final_r_mice2.log 2>&1 && cp $X/final_mice2_r.npz $L/ && echo "drawn $(date +%H:%M)" || echo FAILED
tail -n 1 $L/final_r_mice2.log | cut -c1-300; echo finished
EOF
  rsync -a -e "$S3" $T/states_r5_mice2.npz $H3:/tmp/siclink260/ && rsync -a -e "$S3" $U/job136.sh $H3:/workspace/siclink/scripts/exp260_task4/ && $S3 $H3 "cd /workspace/siclink/scripts/exp260_task4; setsid bash job136.sh > /workspace/siclink/out/job136.log 2>&1 < /dev/null & sleep 1; echo started job136";;
look) $S3 $H3 "tail -qn 1 /workspace/siclink/out/final_q_mice2.log /workspace/siclink/out/final_r_mice2.log 2> /dev/null | cut -c1-230; ls /workspace/siclink/out/ | tr '\n' ' '; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader"
  $S1 $H1 "tail -n 3 /workspace/siclink/out/job135.log | cut -c1-300" 2> /dev/null; ls /Volumes/; date "+%H:%M";;
esac
