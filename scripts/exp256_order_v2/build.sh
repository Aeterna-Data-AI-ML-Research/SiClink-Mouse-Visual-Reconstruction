# EXP256/257: package, notebook, local run of the notebook. Nothing here touches the network.
R=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; P=/Users/mz/.venvs/siclink/bin/python; S=/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad
K=$R/kaggle_kernels/siclink-task3-fusion; L=$R/runs/exp256_order_v2
cd $R/scripts/exp256_order_v2 || exit 1
read T3 CH REH GEN S2 < $L/final_names.txt      # decode, order, rehearsal of the same recipe, image generator, Task 2 answers of mouse 2
[ -n "$S2" ] || { echo "final_names.txt needs five names"; exit 1; }
echo "decode $T3, order $CH, rehearsal $REH, generator $GEN, Task 2 mouse 2 $S2"
rm -rf $S/order_bundle; mkdir -p $S/order_bundle
$P -B pack.py $S/order_bundle $T3 "" $S2 $CH $REH $GEN auto auto || exit 2
cp $K/dataset/README.md $K/dataset/dataset-metadata.json $S/order_bundle/
find $S/order_bundle -name "._*" -delete
cd $K || exit 1
$P build_notebook_v2.py || exit 3
grep -c "@@" order_v2.py && echo "placeholders are left in the notebook"
rm -rf $S/order_out; mkdir -p $S/order_out
SICLINK_INPUT="$S/order_bundle:$R/data/official_dataset/train" SICLINK_WORK=$S/order_out MPLBACKEND=Agg $P -B order_v2.py > $L/notebook_local.log 2>&1 || { tail -n 20 $L/notebook_local.log; exit 4; }
grep -v "^$" $L/notebook_local.log | tail -n 50
ls -la $S/order_bundle $S/order_out | grep -v "\._"
[ -f $S/order_out/submission.csv ] && ! grep -q "@@\|GATE_VALUE" $K/siclink-task3-fusion.ipynb && $P -I $R/scripts/exp256_order_v2/verify_csv.py $S/order_out/submission.csv $S/order_out/submission.csv && echo "finished ok" > $S/order_out/ok.txt && echo "local test passed"
