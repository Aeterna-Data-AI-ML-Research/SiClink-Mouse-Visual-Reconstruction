# EXP260: search over size and training settings of the vision model, one change at a time against s7 (.474 / .525; copies .473 / .523). Only the shares, no predictions.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 L
B="clean=1 drop=.2 wd6=1 wd=.3 epochs=48 quick=1"
one() { t=$1; shift; grep -q averaged $L/core_$t.log 2> /dev/null || python -u core.py tag=$t "$@" > $L/core_$t.log 2>&1; rm -f /tmp/siclink260/core_$t.pt; echo "$t ${*#*quick=1} :: $(grep averaged $L/core_$t.log | cut -c1-140) $(grep Error $L/core_$t.log)"; }
export -f one
while read t rest; do echo "$t $B $rest"; done <<'R' | xargs -P 3 -I{} bash -c 'one {}'
c01 rank=3
c02 rank=10
c03 fc=32 cc=64
c04 fc=96 cc=192
c05 jit=2
c06 jit=0
c07 drop=.35
c08 drop=.1
c09 wd=1 wd6=3
c10 wd6=.3
c11 lr=1.2e-3
c12 lr=5e-3
c13 w6=1
c14 w6=5
c15 bs=32
c16 epochs=30
c17 epochs=100
c18 wd6=3
R
