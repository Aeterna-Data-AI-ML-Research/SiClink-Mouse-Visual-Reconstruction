# EXP262, Dec 27: drawing of mouse 1 with the large practice set (states_r3_mice1 from the Mac), as job125.sh otherwise
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4; cd /workspace/siclink/scripts/exp260_task4 || exit 1
python -u mbr.py mice1 _AB pool 1,1,1,.5,0,0,0,0,0,0 f2+best temp=3.5 steps=300 n=16 lr=.4 full=1 fresh=10 rep=20 oof=oofg states=r3 test=1 out=_p > $L/final_p_mice1.log 2>&1 && cp $X/final_mice1_p.npz $L/ && echo "drawn $(date +%H:%M)" || echo FAILED
tail -n 1 $L/final_p_mice1.log | cut -c1-300; echo finished
