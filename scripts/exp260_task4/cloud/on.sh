#!/bin/bash
# start a job (detached) on the machine of keep.sh, after uploading the current scripts      usage: on.sh out_dir job.sh
H=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4; A=$(cat "$1/address") || exit 1; S=${A% *}; R=${A##* }; J=$(basename "$2" .sh)
$S $R "mkdir -p /workspace/siclink/sources/participant_package_en" && rsync -az --exclude __pycache__ --exclude "._*" -e "$S" $H/../../sources/participant_package_en/src $R:/workspace/siclink/sources/participant_package_en/ && rsync -az -e "$S" $H/*.py $H/cloud/job*.sh $R:/workspace/siclink/scripts/exp260_task4/ && $S $R "cd /workspace/siclink/scripts/exp260_task4; setsid bash $J.sh > /workspace/siclink/out/$J.log 2>&1 < /dev/null & sleep 1; echo started $J"
