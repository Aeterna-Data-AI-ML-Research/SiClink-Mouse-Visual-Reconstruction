# EXP262: predictions of the full models (all training characters) for the rare Unicode characters, for the next final drawing. After job106.sh.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export X L
until grep -q '^finished' $L/job106.log; do sleep 3; done
python -u predict.py poolrr _rrG g1,g2,g3,g4 -1 whole 2>&1 | tail -n 2
cp $X/e_mice?_6_rrG.npz $L/ && echo finished
