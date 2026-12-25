# 1 local test on the clean package, 2 private upload of both, 3 check Kaggle's run, 4 make both public, 5 check again. Never submits.
R=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; K=$R/kaggle_kernels/siclink-task3-fusion; H=$K/public; S=/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad
P=/Users/mz/.venvs/siclink/bin/python; KG=/Users/mz/Library/Python/3.14/bin/kaggle; DS=moranzavdi/siclink-presentation-order-data; NB=moranzavdi/siclink-presentation-order-lb-91-54
FONT=/Volumes/pics/kaggle/SiClink/Untitled/.cache_tmp/bowen_calibrated/SourceHanSansSC-Regular.otf; B=$S/public_bundle
say() { echo "[$(date +%H:%M)] $*"; }
push() {  # private|public
  rm -rf $S/push; mkdir -p $S/push; cp $K/siclink-task3-fusion.ipynb $S/push/
  $P -c "
import json; m=json.load(open('$K/kernel-metadata.json')); m['is_private']='$1'!='public'; json.dump(m,open('$S/push/kernel-metadata.json','w'),indent=1)"
  find $S/push -name "._*" -delete
  $KG kernels push -p $S/push > $S/push.log 2>&1; grep -v outdated $S/push.log | tail -n 3
  NB=$(sed -n 's|.*kaggle.com/\(code/\)\{0,1\}\([a-z0-9-]*/[a-z0-9-]*\).*|\2|p' $S/push.log | tail -n 1); [ -n "$NB" ] || { say "push failed"; exit 6; }; say "address $NB"
  $P -c "
import json; p='$K/kernel-metadata.json'; m=json.load(open(p)); m['id']='$NB'; json.dump(m,open(p,'w'),indent=2)"
  sleep 75
  check
}
check() {  # wait for Kaggle's run, then compare its output with the tested package
  for i in $(seq 1 60); do st=$($KG kernels status $NB 2>&1 | tail -n 1); case "$st" in *COMPLETE*) break;; *ERROR*|*CANCEL*) say "$st"; $KG kernels output $NB -p $S/order_kaggle > /dev/null 2>&1; exit 2;; esac; sleep 15; done
  say "$st"; rm -rf $S/order_kaggle; mkdir -p $S/order_kaggle; $KG kernels output $NB -p $S/order_kaggle > /dev/null 2>&1
  cat $S/order_kaggle/report.json; $P -I $R/scripts/exp256_order_v2/verify_csv.py $S/order_kaggle/submission.csv $S/order_out/submission.csv || { say "output check failed"; exit 3; }
}
open_both() {
  say "both passed, making them public"
  $P $H/document.py $B $FONT --public | tail -n 1; grep -q '"isPrivate": false' $H/dataset-metadata.json || exit 5
  $KG datasets metadata $DS --update -p $H 2>&1 | grep -v "%\|outdated" | tail -n 2
  push public
  $KG datasets list --user moranzavdi --search presentation -v 2>&1 | grep -v outdated; $KG kernels list --user moranzavdi --search "presentation order" 2>&1 | grep -v outdated | cut -c1-150
  say "finished"
}
if [ "$1" = "resume" ]; then say "checking the private run"; check; open_both; exit 0; fi
say "local package and test"
$P $H/publicize.py $S/doc_bundle $B $FONT || exit 1
cd $K && $P build_notebook_v2.py || exit 1
rm -rf $S/order_out3; mkdir -p $S/order_out3
SICLINK_INPUT="$B:$R/data/official_dataset/train" SICLINK_WORK=$S/order_out3 MPLBACKEND=Agg $P -B order_v2.py > $R/runs/exp256_order_v2/notebook_public.log 2>&1 || { tail -n 15 $R/runs/exp256_order_v2/notebook_public.log; exit 1; }
$P -I $R/scripts/exp256_order_v2/verify_csv.py $S/order_out3/submission.csv $S/order_out/submission.csv || exit 1
grep "against the package" $R/runs/exp256_order_v2/notebook_public.log
[ "$1" = "local" ] && { ls -la $B | grep -v "\._"; exit 0; }
say "private dataset"
find $B $H -name "._*" -delete
$KG datasets create -p $B --dir-mode zip 2>&1 | grep -v "%\|outdated" | tail -n 3
sleep 30; for i in $(seq 1 20); do st=$($KG datasets status $DS 2>&1 | tail -n 1); [ "$st" = "ready" ] && break; sleep 10; done; say "dataset $st"; [ "$st" = "ready" ] || exit 4
$KG datasets metadata $DS --update -p $H 2>&1 | grep -v "%\|outdated" | tail -n 2
say "private notebook"; push private
open_both
