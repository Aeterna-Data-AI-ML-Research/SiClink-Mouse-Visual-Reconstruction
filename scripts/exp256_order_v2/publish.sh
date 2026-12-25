# private dataset version -> private notebook version -> wait -> download -> verify. Does not submit.
R=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; P=/Users/mz/.venvs/siclink/bin/python; S=/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad
KG=/Users/mz/Library/Python/3.14/bin/kaggle; DS=moranzavdi/siclink-task3-fusion-inputs; NB=moranzavdi/siclink-task-3-fusion-generator-lb-63-180; K=$R/kaggle_kernels/siclink-task3-fusion
say() { echo "[$(date +%H:%M)] $*"; }
grep -q "finished ok" $S/order_out/ok.txt 2>/dev/null || { say "local test has not passed"; exit 1; }
find $S/order_bundle -name "._*" -delete
if [ "$1" != "skipdata" ]; then
  say "dataset"; $KG datasets version -p $S/order_bundle -m "Presentation order, clean Task 1, source code" --dir-mode zip 2>&1 | tail -n 4
  sleep 30
  for i in $(seq 1 40); do st=$($KG datasets status $DS 2>&1 | tail -n 1); [ "$st" = "ready" ] && break; sleep 15; done
  say "dataset status: $st"; $KG datasets files $DS 2>&1 | head -n 14 | cut -c1-90
fi
rm -rf $S/push; mkdir -p $S/push; cp $K/siclink-task3-fusion.ipynb $K/kernel-metadata.json $S/push/; find $S/push -name "._*" -delete
grep -q '"is_private": true' $S/push/kernel-metadata.json || { say "metadata is not private"; exit 1; }
say "notebook"; $KG kernels push -p $S/push 2>&1 | tail -n 3
sleep 60
for i in $(seq 1 120); do st=$($KG kernels status $NB 2>&1 | tail -n 1); case "$st" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*) say "$st"; $KG kernels output $NB -p $S/order_kaggle 2>&1 | tail -n 3; exit 2;; esac; sleep 20; done
say "$st"
rm -rf $S/order_kaggle; mkdir -p $S/order_kaggle; $KG kernels output $NB -p $S/order_kaggle 2>&1 | tail -n 4
ls -la $S/order_kaggle | grep -v "\._"; cat $S/order_kaggle/report.json
$P -I $R/scripts/exp256_order_v2/verify_csv.py $S/order_kaggle/submission.csv $S/order_out/submission.csv
say "done"
