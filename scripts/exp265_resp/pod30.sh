#!/bin/bash
# helper while the external drive is away: pod30.sh run "remote command" | pod30.sh save (copies the machine's results to /tmp/siclink262/save30) | pod30.sh put file... (to /tmp/siclink260 on the machine)
K=$HOME/.runpod/ssh/runpodctl-ssh-key; D=/tmp/siclink262/save30; mkdir -p $D; R=root@209.170.80.132
S="ssh -p 14130 -i $K -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$D/known_hosts -o ConnectTimeout=15 -o ServerAliveInterval=20"
case "$1" in
  run) shift; $S $R "$@" ;;
  save) rsync -az --exclude "poolpr2_z.npz" --exclude "e_mice*_pr2G3.npz" -e "$S" $R:/workspace/siclink/out/ $D/ && echo "small results saved $(date +%H:%M)"; [ "$2" = all ] && rsync -a -e "$S" $R:/workspace/siclink/out/ $D/ && echo "all results saved $(date +%H:%M)" ;;
  put) shift; rsync -az -e "$S" "$@" $R:/tmp/siclink260/ && echo "sent" ;;
esac
