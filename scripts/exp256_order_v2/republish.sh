# text or code change only: same data package. local test, then upload and verify
R=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; P=/Users/mz/.venvs/siclink/bin/python; S=/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad; K=$R/kaggle_kernels/siclink-task3-fusion
cd $K || exit 1
$P build_notebook_v2.py || exit 1
mkdir -p $S/order_out2
SICLINK_INPUT="$S/order_bundle:$R/data/official_dataset/train" SICLINK_WORK=$S/order_out2 MPLBACKEND=Agg $P -B order_v2.py > $R/runs/exp256_order_v2/notebook_local2.log 2>&1 || { tail -n 20 $R/runs/exp256_order_v2/notebook_local2.log; exit 2; }
$P -I $R/scripts/exp256_order_v2/verify_csv.py $S/order_out2/submission.csv $S/order_out/submission.csv || exit 3
bash $R/scripts/exp256_order_v2/publish.sh skipdata
