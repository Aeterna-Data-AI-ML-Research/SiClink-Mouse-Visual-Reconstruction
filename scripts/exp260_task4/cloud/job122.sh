# EXP262: the 149 building programs of programs.py to programs5.py (38,979 pictures, all with the same weight) as one more kind of the broad practice set: predictions of the full models (sent back in 300 directions) and of the
# half models, then the open test on held-out families (arm "programs" against "broad 1"). Rule, fixed before the run: used only if all held-out families together gain more than one standard error in the mean of both mice.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
python -u predict.py poolpr _prG g1,g2,g3,g4 -1 whole 2>&1 | tail -n 2 && python $X/project300.py _prG _prG3 && python -u predict.py poolpr _pr u1,u2,u3,u4 0 whole 2>&1 | tail -n 2; ls $L/e_mice1_6_prG3.npz $L/e_mice2_6_prG3.npz || exit 2
echo "predictions done $(date +%H:%M)"; while pgrep -f "[b]ash job118.sh" > /dev/null; do sleep 5; done
for m in mice1 mice2; do python -u $X/broadgpu_pr.py $m each=24 steps=60 n=16 seed=2 nk=1 > $L/broadpr_$m.log 2>&1 & done; wait
for m in mice1 mice2; do grep official $L/broadpr_$m.log | cut -c1-90; tail -n 13 $L/broadpr_$m.log | grep "first arm\|all held" | cut -c1-160; done; echo finished
