# EXP262: a copy of the drawing code and of the official scorer on the internal disk (the external one was unreachable for a moment at 22:0x on December 25)
W=/Volumes/pics/kaggle/SiClink/wt-o3q3w6
L=/tmp/siclink262
mkdir -p $L/scripts $L/sources/participant_package_en
rsync -a --delete --exclude '._*' --exclude __pycache__ --exclude cloud $W/scripts/exp260_task4 $L/scripts/
rsync -a --delete --exclude '._*' --exclude __pycache__ $W/sources/participant_package_en/src $L/sources/participant_package_en/
diff -rq -x '._*' -x __pycache__ $W/sources/participant_package_en/src $L/sources/participant_package_en/src && echo "scorer copy identical"
mkdir -p $L/scripts/exp252_neuroclip_t3; rsync -a $W/scripts/exp252_neuroclip_t3/v10_blocks.py $W/scripts/exp252_neuroclip_t3/v10_encoder.py $L/scripts/exp252_neuroclip_t3/      # for respond.py
