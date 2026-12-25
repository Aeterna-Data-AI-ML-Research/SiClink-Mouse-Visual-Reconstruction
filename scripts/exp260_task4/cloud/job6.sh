cd /workspace/siclink/scripts/exp260_task4 || exit 1; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
O=1,1,1,.5,0,0,0,0,0,0; N=1,1,1,.5,.5,.7,.5,.3,0,0
python honest2.py mice1 _AX poolx $N 200,500 .2,.5
python honest2.py mice2 _AX poolx $O 100,200,300,500,800 0,.5
python honest2.py mice2 _AX poolx $N 200,500 .2,.5
