# EXP265, Dec 27: ten times the pictures of the 149 building programs (same programs, other seeds; no recording is read), their predicted responses, and the test on training recordings whether the denser set is worth something
# (exp262_new/broadgpu_dn.py). Rule, fixed before the run: "dense, same share" goes into the next drawing if on the program shapes (cut .6) it gains more than two standard errors, both mice together, AND on the 343 measured check
# characters it is not more than one standard error below the set in use. "dense, weight 1" is only reported: how much share the programs should have cannot be read from training recordings.
X=/tmp/siclink260; G=$X/gen; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; N=${1:-16}
U=/Volumes/pics/kaggle/SiClink/Untitled/.cache_tmp; DL=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/fonts_download/shs_bold
mkdir -p $U/bowen_calibrated $DL /tmp/siclink262/dl_ids /tmp/siclink262/up_e /Volumes/pics/kaggle/CASMI/tmp || exit 1
ln -sf $G/SourceHanSansSC-Regular.otf $G/characters.txt $U/bowen_calibrated/; ln -sf $G/Unihan-17.0.0.zip $U/; ln -sf $G/SourceHanSansSC-Bold.otf $DL/; ln -sf $G/ids.txt /tmp/siclink262/dl_ids/; ln -sf $G/train2748.npz /tmp/siclink262/up_e/
python -c "import scipy, PIL; from PIL import features; assert features.check('freetype2')" 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
cd /workspace/siclink/scripts/exp260_task4 || exit 1
(OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 python -u predict.py poolpr _pr u1,u2,u3,u4 0 whole > $L/pred_pr.log 2>&1; echo "first pool predicted $(date +%H:%M)") &
cd $G/code || exit 1; export PG_OUT=_x OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [ ! -f $X/poolpr2.npz ]; then
  PG_SEEDS=5:50 python -u programs.py $G/dump.txt $N 2>&1 | tail -n 1; PG_SEEDS=2:20 python -u programs2.py $G/dump.txt $N 2>&1 | tail -n 1; PG_SEEDS=5:50 python -u programs3.py $N 2>&1 | tail -n 1
  PG_SEEDS=2:20 python -u programs4.py $G/dump.txt $N 2>&1 | tail -n 1; PG_SEEDS=2:20 python -u programs5.py $G/dump.txt $N 2>&1 | tail -n 1
  python -u mkpr2.py _x $L || exit 2
fi
echo "pictures made $(date +%H:%M)"; wait; export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5; cd /workspace/siclink/scripts/exp260_task4
python -u predict.py poolpr2 _pr2G g1,g2,g3,g4 -1 whole 2>&1 | tail -n 2 && python $X/project300.py _pr2G _pr2G3 && python -u predict.py poolpr2 _pr2 u1,u2,u3,u4 0 whole 2>&1 | tail -n 2; ls $L/e_mice1_6_pr2G3.npz $L/e_mice2_6_pr2G3.npz $X/e_mice1_6_pr2.npz $X/e_mice1_6_pr.npz || exit 3
echo "predictions done $(date +%H:%M)"; free -g | sed -n 2p
for m in mice1 mice2; do python -u $X/broadgpu_dn.py $m each=24 steps=60 n=16 seed=2 check=343 > $L/dense_$m.log 2>&1; grep "official" $L/dense_$m.log | cut -c1-150; tail -n 14 $L/dense_$m.log | cut -c1-230; done; echo finished
