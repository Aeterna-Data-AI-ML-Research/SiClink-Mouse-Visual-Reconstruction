cd /Volumes/pics/kaggle/SiClink/Untitled || exit 1
for m in mice1 mice2; do NO_SUBMIT=True PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /Users/mz/.venvs/siclink/bin/python -B ../wt-o3q3w6/scripts/exp254_t1_cross_session/t2_exp192_logits.py $m; done
