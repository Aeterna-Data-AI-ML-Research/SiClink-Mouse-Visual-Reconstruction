# usage: push.sh out_dir      sends the current scripts (no data) to the rented machine
A=$(cat $1/address); H=${A##* }; cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4 && rsync -a -e "${A% *}" --exclude '._*' ./*.py $H:/workspace/siclink/scripts/exp260_task4/ && echo "scripts sent"
