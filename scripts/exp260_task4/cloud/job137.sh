# EXP262, Dec 27: drawing of mouse 2 with belief r6 (all added kinds at weight 8, rule of job135.sh met), as job132.sh otherwise
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4; cd /workspace/siclink/scripts/exp260_task4 || exit 1
python -u mbr.py mice2 _AB pool 1,1,1,.5,0,0,0,0,0,0 f2+best+draw7+draw8 temp=3.5 steps=300 n=16 lr=.4 full=1 fresh=10 rep=20 oof=oofg states=r6 test=1 out=_s > $L/final_s_mice2.log 2>&1 && cp $X/final_mice2_s.npz $L/ && echo "drawn $(date +%H:%M)" || echo FAILED
tail -n 1 $L/final_s_mice2.log | cut -c1-300; echo finished
