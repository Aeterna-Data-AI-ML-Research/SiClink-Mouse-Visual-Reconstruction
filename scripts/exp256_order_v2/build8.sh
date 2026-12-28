# EXP262 and EXP264, Dec 27, 12:00: build7.sh with the rescored networks (f4y) and the new Task 4 drawing; folders bundle8, out8. usage: build8.sh task4_mouse1.npz,task4_mouse2.npz [decodes] [rehearsals] [rehearsal images]
# build5.sh with the Task 3 decodes f5w,f4x (time and state clues inside the matching). EXP263: build4.sh for the private notebook (own source folder, own output folders; the public pair is never touched). Package, documents, notebook, local run of the notebook, checks. Nothing here touches the network.     usage: build7.sh task4_mouse1.npz,task4_mouse2.npz
R=/Volumes/pics/kaggle/SiClink/wt-o3q3w6; P=/Users/mz/.venvs/siclink/bin/python; S=/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad; U=/Volumes/pics/kaggle/SiClink/Untitled
K=$R/kaggle_kernels/siclink-private-entry; B=$S/bundle8; O=$S/out8; REL=$U/data/raw/task4_release_2026-12-25/siclink_competition_files
FONT=$U/.cache_tmp/bowen_calibrated/SourceHanSansSC-Regular.otf
cd $R/scripts/exp256_order_v2 || exit 1
rm -rf $B $O; mkdir -p $B $O
$P -B pack7.py $B ${2:-f5y,f4y} t3 g3r _q ${3:-b33w,b24w} ${4:-c1z} $1 || exit 2
$P -B $K/document.py $B $FONT || exit 3
find $B $K -name "._*" -delete
cd $K && $P build_notebook.py || exit 4
SICLINK_INPUT="$B:$U/data/official_dataset/train:$REL/siclink_chinese_character_decoding_dataset/test" SICLINK_WORK=$O MPLBACKEND=Agg $P -B four_tasks.py > $O/run.log 2>&1 || { tail -n 20 $O/run.log; exit 5; }
grep -v "^$\|plt.show\|UserWarning" $O/run.log | cut -c1-220
$P -I $R/scripts/exp256_order_v2/verify4.py $O/submission.csv $S/out4/submission.csv || exit 6
cp $REL/kaggle_submission_adapter/convert_to_kaggle.py $O/ && (cd $O && rm -f submission.zip && zip -q submission.zip submission.csv && $P -I convert_to_kaggle.py --check submission.csv; $P -I convert_to_kaggle.py --check submission.zip; rm -f convert_to_kaggle.py)
ls -la $B $O | grep -v "\._" | cut -c20-120; echo "finished ok" > $O/ok.txt
