#!/usr/bin/env bash
set -euo pipefail
cd /workspace/siclink_inn1
umask 077
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="sources/participant_package_en:.:/workspace/siclink_inn1/deps"
mkdir -p runs/innovative1 data
deadline=runs/innovative1/sprint_a_deadline
if [[ ! -s "$deadline" ]]; then
    printf '%s\n' "$(( $(date +%s) + 3000 ))" > "$deadline"
fi
remaining=$(( $(cat "$deadline") - $(date +%s) ))
cleanup() {
    code=$?
    trap - EXIT
    rm -rf -- /workspace/siclink_inn1/data /workspace/siclink_inn1/.cache_tmp /workspace/siclink_inn1/stage_keep
    test ! -e /workspace/siclink_inn1/data && test ! -e /workspace/siclink_inn1/.cache_tmp &&
        test ! -e /workspace/siclink_inn1/stage_keep || exit 79
    echo "data_and_cache_wiped=true" >&2
    exit "$code"
}
trap cleanup EXIT
test "$remaining" -gt 0

timeout --kill-after=10s "${remaining}s" bash -euo pipefail -c '
    read -r data_url
    read -r baseline_url
    read -r public_url
    printf "%s\n" "$data_url" | python siclink/innovative1/stage_training.py --task1
    for url in "$baseline_url" "$public_url"; do
        printf "url = \"%s\"\n" "$url" | curl --config - --silent --fail --location | tar --warning=no-unknown-keyword -xf -
    done
    unset url data_url baseline_url public_url
    if ! python -c "import scipy, sklearn"; then
        python -m pip -q install --target /workspace/siclink_inn1/deps scipy scikit-learn
    fi
    python -u siclink/innovative1/cuda_parity.py runs/innovative1/sprint_a_cuda_parity.json
    stage() {
        name=$1; seconds=$2; shift 2
        status=0
        timeout --kill-after=5s "${seconds}s" "$@" || status=$?
        printf "%s\n" "$status" > "runs/innovative1/sprint_a_${name}.exit"
        echo "Sprint stage $name exit code $status"
    }
    if [[ "${SPRINT_ONLY:-all}" == t2 ]]; then
        if [[ -d stage_keep/inn1_t2_oof ]]; then
            mv stage_keep/inn1_t2_oof .cache_tmp/
        fi
        stage t2 1800 python -u -m siclink.innovative1.sprint_a t2
        exit
    fi
    stage t1 720 python -u -m siclink.innovative1.sprint_a t1
    stage t2 1200 python -u -m siclink.innovative1.sprint_a t2
    stage t3 120 python -u -m siclink.innovative1.sprint_t3
    stage ids 900 python -u -m siclink.innovative1.sprint_ids
'
