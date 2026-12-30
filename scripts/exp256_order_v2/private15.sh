# EXP267, entry of December 30: the PRIVATE notebook with bundle9 / out9 (the entry of December 27 with one change: mouse 1's newer practice images at four times the weight); notebook text from nbtext11.py (scratch folder k9). The public notebook (LB 110.87) and its public dataset stay as they are. RUN ONLY AFTER THE USER'S YES (given Dec 30: "git commit push, submit latest version").
# Creates (first call) or updates a private dataset and a private notebook from bundle9, runs it on Kaggle, compares Kaggle's output with the local file. Never submits, never writes to the public pair.
R=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; P=/Users/mz/.venvs/siclink/bin/python; S=/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad
KG=/Users/mz/Library/Python/3.14/bin/kaggle; DS=moranzavdi/siclink-tasks-private-inputs; NBID=moranzavdi/siclink-private-entry; K=$S/k9; O=$S/out9; B=$S/bundle_private; N=$S/push_private
say() { echo "[$(date +%H:%M)] $*"; }
grep -q "finished ok" $O/ok.txt 2>/dev/null || { say "local test has not passed"; exit 1; }
rm -rf $B $N; mkdir -p $B $N; cp $S/bundle9/* $B/; find $B -name "._*" -delete
$P - "$B" "$N" "$K" "$DS" "$NBID" <<'E' || exit 1
import json, sys
B, N, K, DS, NB = sys.argv[1:]
json.dump({'title': 'SiClink Tasks Private Inputs', 'id': DS, 'isPrivate': True, 'licenses': [{'name': 'other'}]}, open(f'{B}/dataset-metadata.json', 'w'), indent=1)
m = json.load(open(f'{K}/kernel-metadata.json'))
m.update(id=NB, title='SiClink Private Entry', code_file='siclink-private-entry.ipynb', is_private=True, dataset_sources=[DS])
assert m['is_private'] is True and 'four-tasks' not in json.dumps(m)
json.dump(m, open(f'{N}/kernel-metadata.json', 'w'), indent=2)
nb = json.load(open(f'{K}/siclink-four-tasks.ipynb'))
note = '**Private working copy of December 30, 2026.** Same code as the public notebook *SiClink | All Four Tasks | LB 110.87*; the Task 3 answers and the Task 4 drawings are newer.\n\n'
c = next(c for c in nb['cells'] if c['cell_type'] == 'markdown')
c['source'] = [note] + (c['source'] if isinstance(c['source'], list) else [c['source']])
json.dump(nb, open(f'{N}/siclink-private-entry.ipynb', 'w'), ensure_ascii=False, indent=1)
E
if $KG datasets files $DS 2>&1 | grep -q MANIFEST; then n0=$($KG datasets files $DS 2>&1 | grep MANIFEST); say "new version of the private dataset"; $KG datasets version -p $B -m "update" --dir-mode zip 2>&1 | grep -v "%\|outdated" | tail -n 1
else n0=none; say "create the private dataset"; $KG datasets create -p $B --dir-mode zip 2>&1 | grep -v "%\|outdated" | tail -n 2; fi
sleep 12; for i in $(seq 1 40); do n1=$($KG datasets files $DS 2>&1 | grep MANIFEST); [ -n "$n1" ] && [ "$n1" != "$n0" ] && break; sleep 5; done; [ -n "$n1" ] && [ "$n1" != "$n0" ] || { say "dataset not ready"; exit 4; }
say "dataset ready; push the private notebook"; $KG kernels push -p $N > $S/push_private.log 2>&1; grep -v outdated $S/push_private.log | tail -n 2
NB=$(sed -n 's|.*kaggle.com/\(code/\)\{0,1\}\([a-z0-9-]*/[a-z0-9-]*\).*|\2|p' $S/push_private.log | tail -n 1); [ "$NB" = "$NBID" ] || { say "unexpected notebook name: $NB"; exit 6; }
sleep 25; for i in $(seq 1 120); do st=$($KG kernels status $NB 2>&1 | tail -n 1); case "$st" in *COMPLETE*) break;; *ERROR*|*CANCEL*) say "$st"; exit 2;; esac; sleep 6; done; say "$st"
rm -rf $S/kaggle_private; mkdir -p $S/kaggle_private; $KG kernels output $NB -p $S/kaggle_private > /dev/null 2>&1
$P -I $R/scripts/exp256_order_v2/verify4.py $S/kaggle_private/submission.csv $O/submission.csv
for u in code/$NB datasets/$DS code/moranzavdi/siclink-all-four-tasks-lb-110-87 datasets/moranzavdi/siclink-four-tasks-data; do echo "$u without login: $(curl -s -o /dev/null -w '%{http_code}' https://www.kaggle.com/$u)"; done; say "done"
