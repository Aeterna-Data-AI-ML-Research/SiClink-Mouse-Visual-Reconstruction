# EXP260: the helpful settings of job9 together (one run each, same check characters)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 L
while pgrep -f '[b]ash job9.sh' > /dev/null; do sleep 2; done
B="clean=1 wd6=1 wd=.3 epochs=48 quick=1"
one() { t=$1; shift; grep -q averaged $L/core_$t.log 2> /dev/null || python -u core.py tag=$t "$@" > $L/core_$t.log 2>&1; rm -f /tmp/siclink260/core_$t.pt; echo "$t ${*#*quick=1} :: $(grep averaged $L/core_$t.log | cut -c1-140) $(grep Error $L/core_$t.log)"; }
export -f one
while read t rest; do echo "$t $B $rest"; done <<'R' | xargs -P 3 -I{} bash -c 'one {}'
g01 drop=.2 w6=5 fc=96 cc=192
g02 drop=.1 w6=5
g03 drop=.2 w6=10
g04 drop=.1 w6=5 fc=96 cc=192
g05 drop=.2 w6=5 seed=1
g06 drop=.2 w6=10 fc=96 cc=192
R
