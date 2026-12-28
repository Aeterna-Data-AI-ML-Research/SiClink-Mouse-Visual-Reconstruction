# EXP262: ordinary characters with strokes removed (strokeout.py): predicted with the held-out models. Pictures and training recordings only.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out
python -u predict.py poolso _so u1,u2,u3,u4 0 whole 2>&1 | tail -n 1
sed 's#_6_gw.npz#_6_so.npz#; s#/out/gwP_#/out/soP_#' $X/proj.py > $X/proj3.py && python $X/proj3.py && echo finished
