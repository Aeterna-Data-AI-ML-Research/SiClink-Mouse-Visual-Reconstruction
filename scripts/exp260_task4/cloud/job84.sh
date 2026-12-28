# EXP262, second half of job83 with the weights used as in the real drawing (prior=1) and, on simulated mixes, what learning the kinds of shapes from the responses would bring: learned model of signs (glyphmodel.py), trained WITHOUT composed signs, then the search with it on kinds of shapes that neither the list nor the model holds (30 beside, 31 above, 32 three parts), on kinds they hold (1 font, 3 strokes) and on the real check characters
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 X L
[ -f $X/pool.npz ] || ln -s $X/poolxn.npz $X/pool.npz
W=$(python -c "w = open('$X/w_n.txt').read().strip().split(','); w[30:34] = ['0'] * 4; print(','.join(w))"); echo "weights $W"; export W
[ -f $X/resp_u.pt ] || python -u respond.py u u1,u2,u3,u4 > $L/respond_u.log 2>&1
[ -f $X/glyph.pt.done ] || { python -u glyphmodel.py train poolxn $W 11 skip=30,31,32,33 > $L/glyph_train.log 2>&1 && touch $X/glyph.pt.done; } || { echo FAILED train; tail -n 3 $L/glyph_train.log; exit 1; }
wait; [ -f $L/show_glyph.npy ] || python glyphmodel.py sample glyph; cp $X/show_glyph.npy $X/glyph.pt $L/; echo trained
one() { m=$1; n=$2; t=$3; shift 3; python -u mbr2.py $m _XN poolxn $W best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 out=_$n "$@" > $L/draw9_${n}_$m.log 2>&1 || tail -n 2 $L/draw9_${n}_$m.log | cut -c1-200; cp $X/d_${m}_6_bestx_$n.npz $L/v_${n}_$m.npz; echo "$n $m done"; }
S="rep=20 sim=40 simk=1,3,30,31,32 only=20"
export GLYPH=glyph
one mice1 gs1 3.5 $S chain=u:24:32:0 & one mice1 gs0 3.5 $S mix=1,2,3; wait
one mice1 gc1 2.5 rep=5 chain=u:24:32:0 & one mice1 gc0 2.5 rep=5; wait
one mice2 gs1 2 $S chain=u:24:32:0 & one mice2 gs0 2 $S mix=1,2,3; wait
one mice2 gc1 1.5 rep=5 chain=u:24:32:0 & one mice2 gc0 1.5 rep=5; wait
echo finished
