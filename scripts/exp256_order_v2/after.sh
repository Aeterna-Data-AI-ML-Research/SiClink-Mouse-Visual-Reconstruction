# waits for the official scores, writes them into the notebook text, then packs and tests everything
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6 || exit 1
L=runs/exp256_order_v2; N=kaggle_kernels/siclink-task3-fusion/order_v2.py
while pgrep -f "imgs.py score n1h" > /dev/null; do sleep 3; done
cp /Volumes/pics/kaggle/CASMI/tmp/claude-501/-Volumes-pics-kaggle-SiClink-wt-o3q3w6/9604cd02-8c9a-44e5-9a13-42862ab728fa/tasks/bt8qljsws.output $L/imgs_n1h.log
cat $L/imgs_n1h.log
[ -f $L/imgs_n1h.npz ] || { echo "no scores"; exit 1; }
V=$(sed -n 's/^gate *\([0-9.]*\) .*/\1/p' $L/imgs_n1h.log)
echo "gate $V"
sed -i '' "s/@@GATE@@/$V/" $N
bash scripts/exp256_order_v2/build.sh
