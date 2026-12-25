# new private dataset version with the documentation, then the page settings. Stops if anything would make it public.
S=/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad; H=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/kaggle_kernels/siclink-task3-fusion/dataset
KG=/Users/mz/Library/Python/3.14/bin/kaggle; DS=moranzavdi/siclink-task3-fusion-inputs
find $S/doc_bundle $H -name "._*" -delete
grep -q '"isPrivate": true' $H/dataset-metadata.json || { echo "not marked private, stopping"; exit 1; }
if [ "$1" != "pageonly" ]; then
  $KG datasets version -p $S/doc_bundle -m "Documentation, readable tables of the order and the rehearsal" --dir-mode zip 2>&1 | grep -v "%\|outdated" | tail -n 4
  sleep 25
  for i in $(seq 1 20); do st=$($KG datasets status $DS 2>&1 | tail -n 1); [ "$st" = "ready" ] && break; sleep 10; done; echo "status $st"
fi
$KG datasets metadata $DS --update -p $H 2>&1 | grep -v "%\|outdated" | tail -n 6
sleep 15
rm -rf $S/meta/after; mkdir -p $S/meta/after; $KG datasets metadata $DS -p $S/meta/after > /dev/null 2>&1
/Users/mz/.venvs/siclink/bin/python -c "
import json; d=json.load(open('$S/meta/after/dataset-metadata.json'))['info']
print({k:(v if k!='description' else str(len(v))+' characters') for k,v in d.items()})"
