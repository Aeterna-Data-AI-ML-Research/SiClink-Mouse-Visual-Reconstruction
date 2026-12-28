# EXP262: the final check of the new drawing step on the 257 characters that were not used for its settings (was running on the Mac; same models _AB, errors oofu, start w0)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in "mice1 2.5" "mice2 1.5"; do set -- $s; python mbr.py $1 _AB pool 1,1,1,.5,0,0,0,0,0,0 w0 oof=oofu out=_r1 only=-4 full=1 steps=120 lr=.4 fresh=10 temp=$2 > $L/check257_$1.log 2>&1; cp $X/d_$1_6_w0x_r1.npz $L/; grep "temperature.*official\|Error" $L/check257_$1.log | cut -c1-260; done
echo finished
