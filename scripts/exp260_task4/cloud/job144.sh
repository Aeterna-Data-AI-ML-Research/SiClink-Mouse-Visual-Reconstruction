# EXP271, Dec 29: drawing of mice2 with belief u (the pair pool of font-cut halves at 30% of the prior, shares learned from the other mouse; exp271_parts/pairstates.py), all drawing settings as for drawing s of the package in use
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4; cd /workspace/siclink/scripts/exp260_task4 || exit 1
python -m pip install -q --break-system-packages scipy pillow > /dev/null 2>&1
python -u mbr.py mice2 _AB pool 1,1,1,.5,0,0,0,0,0,0 f2+best+draw7+draw8 temp=3.5 steps=300 n=16 lr=.4 full=1 fresh=10 rep=20 oof=oofg states=u test=1 out=_u > $L/final_u_mice2.log 2>&1 && cp $X/final_mice2_u.npz $L/ && echo "drawn $(date +%H:%M)" || echo FAILED
tail -n 1 $L/final_u_mice2.log | cut -c1-300; echo finished
