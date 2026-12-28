# EXP262: rare characters outside the hosts' font (plango.py): drawn here, then predicted as in job92.sh. Public font and training recordings only; no test recordings.
X=/tmp/siclink260; L=/workspace/siclink/out; cd /workspace/siclink/scripts/exp260_task4 || exit 1
python -c 'import scipy, PIL' 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | grep -v WARN | tail -n 1
OMP_NUM_THREADS=1 python -u ../exp262_new/plango.py 6 || exit 1
cp $X/plango.npz $L/
bash cloud/job92.sh 2>/dev/null || bash /workspace/siclink/scripts/job92.sh
