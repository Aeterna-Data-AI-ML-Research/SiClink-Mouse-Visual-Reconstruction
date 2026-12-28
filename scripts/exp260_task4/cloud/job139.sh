# EXP265: the test of job138.sh for both mice at the same time (same rule; started once the predictions of job138.sh exist)
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6; cd /workspace/siclink/scripts/exp260_task4 || exit 1
ls $X/e_mice1_6_pr2.npz $X/e_mice2_6_pr2.npz $X/e_mice1_6_pr.npz $X/poolpr2.npz > /dev/null || exit 3
for m in mice1 mice2; do python -u $X/broadgpu_dn.py $m each=24 steps=60 n=16 seed=2 check=343 > $L/dense_$m.log 2>&1 & done; wait
for m in mice1 mice2; do echo "== $m"; grep "official\|learned" $L/dense_$m.log | cut -c1-600; tail -n 14 $L/dense_$m.log | cut -c1-230; done; echo finished
