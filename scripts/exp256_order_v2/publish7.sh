# EXP261, December 25: the user asked to make the four-task version public. Final files into the dataset, dataset public, notebook public, Kaggle's output against the local file. Never submits.
[ "$1" = "go" ] || { echo "needs the user's go-ahead"; exit 1; }
R=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; P=/Users/mz/.venvs/siclink/bin/python; S=/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad; U=/Volumes/pics/kaggle/SiClink/Untitled
KG=/Users/mz/Library/Python/3.14/bin/kaggle; DS=moranzavdi/siclink-four-tasks-data; K=$R/kaggle_kernels/siclink-four-tasks; B=$S/bundle4; O=$S/out4
say() { echo "[$(date +%H:%M)] $*"; }
grep -q "finished ok" $O/ok.txt 2>/dev/null || { say "local test has not passed"; exit 1; }
find $B $K -name "._*" -delete
n0=$($KG datasets files $DS 2>&1 | grep MANIFEST)
say "dataset"; $KG datasets version -p $B -m "Checked descriptions and source code" --dir-mode zip 2>&1 | grep -v "%\|outdated" | tail -n 1
sleep 12; for i in $(seq 1 40); do n1=$($KG datasets files $DS 2>&1 | grep MANIFEST); [ -n "$n1" ] && [ "$n1" != "$n0" ] && break; sleep 5; done; [ "$n1" != "$n0" ] || { say "no new dataset version"; exit 4; }
$P -c "
import json
for p in ('$B/dataset-metadata.json','$K/dataset-metadata.json'):
    m=json.load(open(p)); assert m['id']=='$DS'; m['isPrivate']=False; json.dump(m,open(p,'w'),indent=1,ensure_ascii=False)
p='$K/kernel-metadata.json'; m=json.load(open(p)); m['id']=open('$S/nb6.txt').read().strip(); m['is_private']=False; json.dump(m,open(p,'w'),indent=2)" || exit 1
say "dataset public"; $KG datasets metadata $DS --update -p $K 2>&1 | grep -v "%\|outdated" | tail -n 1
rm -rf $S/push7; mkdir -p $S/push7; cp $K/siclink-four-tasks.ipynb $K/kernel-metadata.json $S/push7/
say "notebook public"; $KG kernels push -p $S/push7 > $S/push7.log 2>&1; grep -v outdated $S/push7.log | tail -n 1
NB=$(sed -n 's|.*kaggle.com/\(code/\)\{0,1\}\([a-z0-9-]*/[a-z0-9-]*\).*|\2|p' $S/push7.log | tail -n 1); [ -n "$NB" ] || { say "push failed"; exit 6; }; echo $NB > $S/nb7.txt
sleep 25; for i in $(seq 1 120); do st=$($KG kernels status $NB 2>&1 | tail -n 1); case "$st" in *COMPLETE*) break;; *ERROR*|*CANCEL*) say "$st"; exit 2;; esac; sleep 6; done; say "$st"
rm -rf $S/kaggle7; mkdir -p $S/kaggle7; $KG kernels output $NB -p $S/kaggle7 > /dev/null 2>&1
$P -I $R/scripts/exp256_order_v2/verify4.py $S/kaggle7/submission.csv $O/submission.csv
for u in code/$NB datasets/$DS; do echo "$u without login: $(curl -s -o /dev/null -w '%{http_code}' https://www.kaggle.com/$u)"; done; say "done"
