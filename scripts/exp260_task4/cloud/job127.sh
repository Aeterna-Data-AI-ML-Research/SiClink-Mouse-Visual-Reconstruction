# EXP262, Dec 27: about 540,000 more pictures of the stroke kinds (dense.py), predictions of the half and the full models, open test on held-out kinds. Training recordings and open pictures only.
# Rule, fixed before the run (12:13), per mouse, because the learning curve rises for mouse 1 only: used if "dense, same total" gains more than one standard error over the 480 held-out shapes of both seeds; "weight 1" instead only if it beats "same total" by more than one standard error.
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd $X/gen || exit 1; [ -s $X/pooldn.npz ] || python -u dense.py make $X/strokes3500.pkl $X/pooldn.npz each=135000 procs=110 || exit 2
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8; cd /workspace/siclink/scripts/exp260_task4 || exit 1
(python -u predict.py pooldn _dn u1,u2,u3,u4 0 whole 2>&1 | tail -n 2) & (python -u predict.py pooldn _dnG g1,g2,g3,g4 -1 whole 2>&1 | tail -n 2 && python $X/project300.py _dnG _dnG3 $X/) & wait
ls $X/e_mice1_6_dn.npz $X/e_mice1_6_dnG3.npz || exit 3; echo "predictions done $(date +%H:%M)"
for m in mice1 mice2; do for s in 3 4; do python -u $X/broadgpu_dn.py $m each=24 steps=60 n=16 seed=$s nk=1 > $L/dn_${m}_$s.log 2>&1 & done; done; wait
for m in mice1 mice2; do for s in 3 4; do echo "$m seed $s: $(grep 'all held' $L/dn_${m}_$s.log | cut -c1-200)"; done; done; echo finished
