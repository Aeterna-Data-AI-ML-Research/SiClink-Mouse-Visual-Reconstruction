#!/usr/bin/env bash
set -euo pipefail
cd /workspace/siclink_inn1
out=runs/exp99_t1_cal
scratch=.cache_tmp/exp99_t1_cal
mkdir -p "$out" "$scratch/private_links"
umask 077
cleanup() {
    rc=$?
    trap - EXIT
    rm -rf -- /workspace/siclink_inn1/data "/workspace/siclink_inn1/$scratch"
    if test ! -e /workspace/siclink_inn1/data && test ! -e "$scratch"; then
        printf '{"exit_code":%s,"data_wiped":true}\n' "$rc" > "$out/exp70_worker_exit.json"
    fi
    exit "$rc"
}
trap cleanup EXIT
export out scratch
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 ALLOW_KAGGLE_SUBMIT=False
rm -f -- "$out/exp70_worker_exit.json"
export PYTHONPATH="$PWD/deps_matched:$PWD/deps:$PWD/sources/participant_package_en:$PWD"
timeout --kill-after=15s 3000 bash -euo pipefail -c '
read -r training_url
read -r baseline_url
for fold in 0 1; do
    for phase in outer inner; do
        read -r upload_url
        printf "%s\n" "$upload_url" > "$scratch/private_links/fold${fold}_${phase}"
    done
done
printf "url = \"%s\"\n" "$baseline_url" | curl --config - --silent --fail --location | tar --warning=no-unknown-keyword -xf -
printf "%s\n" "$training_url" | python siclink/innovative1/stage_training.py &
stage_pid=$!
if ! python -c "import scipy, sklearn"; then
    python -m pip -q install --target deps scipy scikit-learn
fi
wait "$stage_pid"
python -u siclink/innovative1/cuda_parity.py "$out/exp70_cuda_parity.json"
python -u -m siclink.exp99_t1_cal.exp70_recover'
