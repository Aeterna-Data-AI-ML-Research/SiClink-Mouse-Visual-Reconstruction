# EXP260: predictions for ALL training characters by models that never saw them (eight parts), for an honest and better estimate of the model's errors
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; X=/tmp/siclink260; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 L X
one() { p=$1; [ -f $L/done_p$p ] && return; [ -f $X/t_mice2_p$p.npz ] || flock /tmp/rg.lock python clean2.py $p > $L/clean_p$p.log 2>&1
  [ -f $X/core_p$p.pt ] || python -u core.py tag=p$p part=$p epochs=48 clean=1 drop=.2 wd6=1 wd=.3 > $L/core_p$p.log 2>&1
  flock /tmp/rg.lock python predict.py pool _p$p p$p $p > $L/pred_p$p.log 2>&1; grep share $L/pred_p$p.log | tr '\n' ' '; echo; cp $X/core_p$p.pt $L/; touch $L/done_p$p; }
export -f one
seq 1 7 | xargs -P 4 -I{} bash -c 'one {}'
grep -l Error $L/*_p?.log
