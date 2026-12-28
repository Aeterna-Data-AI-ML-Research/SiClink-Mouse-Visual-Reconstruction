# EXP262: new characters from well-proportioned parts (gwpairs.py): drawn, near-copies dropped, predicted with the held-out models (for the diagnosis and the official test). Open data and training recordings only.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export X L
OMP_NUM_THREADS=1 python -u ../exp262_new/gwpairs.py $X/dump_newest_only.txt 6 $X/gwn.npz || exit 1
until grep -q '^finished' $L/job107.log; do sleep 2; done
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
sed 's#/out/gw_kept.npz#/out/gwn_kept.npz#' ../exp262_new/gwdedupe.py > $X/dd.py
python -u $X/dd.py $X/gwn.npz .93 poolgn || exit 1
python -u predict.py poolgn _gn u1,u2,u3,u4 0 whole 2>&1 | tail -n 1
sed 's#_6_gw.npz#_6_gn.npz#; s#/out/gwP_#/out/gwnP_#' $X/proj.py > $X/proj2.py && python $X/proj2.py && echo finished
