cd /workspace/siclink/scripts/exp260_task4 || exit 1; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=1,1,1,.5,0,0,0,0,0,0
for m in mice1 mice2; do python honest.py $m _AX poolx $O 50,100,200,300,500 .5,.9 & done; wait
