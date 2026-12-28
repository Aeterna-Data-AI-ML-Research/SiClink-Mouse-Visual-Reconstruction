# EXP261: PRIVATE dataset version -> new PRIVATE version of the notebook of December 24 -> wait -> download -> compare with the local file. Never submits, never makes anything public.
R=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; P=/Users/mz/.venvs/siclink/bin/python; S=/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad
KG=/Users/mz/Library/Python/3.14/bin/kaggle; DS=moranzavdi/siclink-four-tasks-data; K=$R/kaggle_kernels/siclink-four-tasks; B=$S/bundle4; O=$S/out4
say() { echo "[$(date +%H:%M)] $*"; }
grep -q "finished ok" $O/ok.txt 2>/dev/null || { say "local test has not passed"; exit 1; }
find $B $K -name "._*" -delete
grep -q '"isPrivate": true' $B/dataset-metadata.json && grep -q "\"id\": \"$DS\"" $B/dataset-metadata.json && grep -q '"is_private": true' $K/kernel-metadata.json || { say "something is not marked private"; exit 1; }
n0=$($KG datasets files $DS 2>&1 | grep MANIFEST)
say "dataset"; $KG datasets version -p $B -m "Final Task 4 drawings of mouse 2, descriptions" --dir-mode zip 2>&1 | grep -v "%\|outdated" | tail -n 1
sleep 12; for i in $(seq 1 40); do n1=$($KG datasets files $DS 2>&1 | grep MANIFEST); [ -n "$n1" ] && [ "$n1" != "$n0" ] && break; sleep 5; done; [ "$n1" != "$n0" ] || { say "no new dataset version"; exit 4; }; say "dataset has the new files"
$KG datasets metadata $DS --update -p $B 2>&1 | grep -v "%\|outdated" | tail -n 1
rm -rf $S/push6; mkdir -p $S/push6; cp $K/siclink-four-tasks.ipynb $K/kernel-metadata.json $S/push6/
say "notebook"; $KG kernels push -p $S/push6 > $S/push6.log 2>&1; grep -v outdated $S/push6.log | tail -n 3
NB=$(sed -n 's|.*kaggle.com/\(code/\)\{0,1\}\([a-z0-9-]*/[a-z0-9-]*\).*|\2|p' $S/push6.log | tail -n 1); [ -n "$NB" ] || { say "push failed"; exit 6; }; echo $NB > $S/nb6.txt
sleep 25; for i in $(seq 1 120); do st=$($KG kernels status $NB 2>&1 | tail -n 1); case "$st" in *COMPLETE*) break;; *ERROR*|*CANCEL*) say "$st"; exit 2;; esac; sleep 6; done; say "$st"
rm -rf $S/kaggle6; mkdir -p $S/kaggle6; $KG kernels output $NB -p $S/kaggle6 > /dev/null 2>&1; cat $S/kaggle6/report.json; echo
$P -I $R/scripts/exp256_order_v2/verify4.py $S/kaggle6/submission.csv $O/submission.csv; say "done"
