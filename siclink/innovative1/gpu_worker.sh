#!/usr/bin/env bash
set -euo pipefail
cd /workspace/siclink_inn1
umask 077
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="sources/participant_package_en:.:/workspace/siclink_inn1/deps"
mkdir -p runs/innovative1 data
deadline_file=runs/innovative1/gpu_deadline
if [[ ! -s "$deadline_file" ]]; then
    printf '%s\n' "$(( $(date +%s) + 2400 ))" > "$deadline_file"
fi
remaining=$(( $(cat "$deadline_file") - $(date +%s) ))

cleanup() {
    status=$?
    trap - EXIT
    rm -rf -- /workspace/siclink_inn1/data /workspace/siclink_inn1/.cache_tmp
    test ! -e /workspace/siclink_inn1/data || exit 79
    echo "data_wiped=true" >&2
    exit "$status"
}
trap cleanup EXIT

test "$remaining" -gt 0
timeout --kill-after=10s "${remaining}s" bash -euo pipefail -c '
    IFS= read -r data_url
    IFS= read -r baseline_url
    printf "%s\n" "$data_url" | python siclink/innovative1/stage_training.py --task1
    # This URL points to the tar created from the fixed controller-side allowlist.
    printf "url = \"%s\"\n" "$baseline_url" | curl --config - --silent --fail --location | tar -xf -
    unset data_url baseline_url
    if ! python -c "import scipy, sklearn"; then
        python -m pip -q install --target /workspace/siclink_inn1/deps scipy scikit-learn
    fi
    python -u siclink/innovative1/cuda_parity.py runs/innovative1/cuda_parity.json
    for arm in ${INN1_ARMS:-a b d}; do
        case "$arm" in
            a|b|d) ;;
            *) echo "Unexpected arm $arm" >&2; exit 2 ;;
        esac
        name="INN1_${arm^^}"
        if [[ -s "runs/innovative1/$name.json" ]]; then
            echo "Resumed $name"
        else
            status=0
            python -u -m "siclink.innovative1.arm_$arm" || status=$?
            printf "%s\n" "$status" > "runs/innovative1/$name.exit"
            echo "Arm $name exit status $status"
        fi
    done
'
