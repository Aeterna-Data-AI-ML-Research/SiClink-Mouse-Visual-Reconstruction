# EXP262: mouse 1 with 78 neurons (exp262_new/few.py), two networks at a time
R=/workspace/few; cd $R; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sed -i "s/dev = 'mps'/dev = 'cuda'/" full/scripts/exp256_order_v2/nce.py
python -u few.py prep $R || { echo FAILED prep; exit 1; }
one() { v=$1; m=$2; cd $R/$v/scripts/exp256_order_v2; python -u arnet6.py $m p2 g3h $v fill=0 img=1 cross=1 epochs=8 > $R/$v.log 2>&1 && { cp ../../runs/exp256_order_v2/argap_${v}_$m.npz $R/$v/; echo "$v done"; } || echo "$v FAILED $(tail -n 1 $R/$v.log | cut -c1-200)"; }
(one all134 mice1; one random78a mice1; one busiest78 mice1) & (one mouse2 mice2; one random78b mice1) & wait
cd $R; python -u few.py judge $R; echo finished
