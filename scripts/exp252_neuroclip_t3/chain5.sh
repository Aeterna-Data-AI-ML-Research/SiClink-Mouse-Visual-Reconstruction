# EXP252 GPU queue: image generator first, then chain4 (more decoders). Usage: chain5.sh PID_TO_WAIT_FOR
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6 || exit 1
P="/Users/mz/.venvs/siclink/bin/python -u -B"; S=scripts/exp252_neuroclip_t3; R=runs/exp252_neuroclip_t3
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 5; done; fi
echo "$(date +%H:%M:%S) generator v2"; $P $S/synth.py train d_all2 --v2 --steps 4000 > $R/synth_d_all2.log 2>&1 || echo "FAILED generator"
echo "$(date +%H:%M:%S) quick look"; $P $S/synth_quick.py d_all2 actions_d.npz all2 > $R/synth_d_quick.log 2>&1 || echo "FAILED quick look"
bash $S/chain4.sh
