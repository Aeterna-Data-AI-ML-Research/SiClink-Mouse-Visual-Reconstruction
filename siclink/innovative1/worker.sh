#!/usr/bin/env bash
set -euo pipefail
cd /workspace/siclink_inn1
umask 077
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="sources/participant_package_en:."
run_folder=runs/innovative1
mkdir -p "$run_folder"

cleanup() {
    status=$?
    trap - EXIT
    rm -rf -- /workspace/siclink_inn1/data
    test ! -e /workspace/siclink_inn1/data || exit 79
    echo "data_wiped=true" >&2
    exit "$status"
}
trap cleanup EXIT

timeout --kill-after=10s 2400s bash -euc '
    python siclink/innovative1/stage_training.py
    python -m pip -q install numpy scipy pyyaml
    python -m pip -q install torch --index-url https://download.pytorch.org/whl/cpu
    python -u -m siclink.innovative1.drift runs/innovative1/INN1_C.json
    if [[ "${INN1_VERIFY_RESUME:-0}" == 1 ]]; then
        cp runs/innovative1/INN1_C.json runs/innovative1/INN1_C.original
        python -u -m siclink.innovative1.drift runs/innovative1/INN1_C.json
        cmp runs/innovative1/INN1_C.original runs/innovative1/INN1_C.json
        echo "resume_verified=true"
    fi
'
