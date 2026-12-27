# EXP262: light real characters at other scales, places and stroke weights (scales.py), predicted with the held-out models. Open data and training recordings only.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u ../exp262_new/scales.py make && python -u predict.py poolsc _sc u1,u2,u3,u4 0 whole 2>&1 | tail -n 1
sed 's#_6_gw.npz#_6_sc.npz#; s#/out/gwP_#/out/scP_#' $X/proj.py > $X/proj4.py && python $X/proj4.py && echo finished
