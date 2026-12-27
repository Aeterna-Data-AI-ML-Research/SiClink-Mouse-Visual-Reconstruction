# EXP262: predictions for the complete final practice set (as job79.sh), then a prior over picture properties learned from training characters (priorfit.py)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c 'import scipy' 2>/dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
until [ -f $X/poolxn.npz ]; do sleep 1; done
( python -u predict.py poolxn _XN u1,u2,u3,u4 0 whole > $L/predA.log 2>&1 ) & ( until [ -f $X/bigpool.npz ]; do sleep 1; done; python -u predict.py bigpool _bign u1,u2,u3,u4 0 whole > $L/predB.log 2>&1 ) & wait
tail -n 1 $L/predA.log | cut -c1-200; tail -n 1 $L/predB.log | cut -c1-200
python ../exp262_new/widepool3.py $(cat $X/w_n.txt) _XN _bign _XBN base=poolxn name=poolxbn > $L/w_n3.txt || exit 1
python -u ../exp262_new/priorfit.py _XBN poolxbn $(cat $L/w_n3.txt) p1 2>&1 | grep -v "common slope" | cut -c1-600
echo finished
