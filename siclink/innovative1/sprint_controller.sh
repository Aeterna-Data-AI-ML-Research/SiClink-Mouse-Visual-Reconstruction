#!/usr/bin/env bash
# Controller work is limited to verified SSH and transferring code/checkpoints.
set -euo pipefail
if [[ "$#" -ne 3 ]]; then
    echo "Usage: sprint_controller.sh root@host pinned-ssh-wrapper s3-url-file" >&2
    exit 2
fi
host=$1
ssh=$2
input=$3
prefix=/workspace/siclink_inn1
results=runs/innovative1
only=${SPRINT_ONLY:-all}
case "$only" in
    all) log="$results/sprint_a.log" ;;
    t2) log="$results/sprint_a_t2_retry.log" ;;
    *) echo "Unsupported Sprint A restart target" >&2; exit 2 ;;
esac
mkdir -p "$results"
"$ssh" "$host" "mkdir -p $prefix/$results"

{
    printf '%s\n' AGENTS.md configs/paths.yaml siclink/innovative1/sprint_worker.sh
    rg --files siclink scripts sources/participant_package_en/src sources/kaggle_submission_adapter \
        -g '*.py' -g '!**/*exp96*' -g '!**/exp96*/**' -g '!**/._*'
} | rsync -ar -e "$ssh" --files-from=- ./ "$host:$prefix/"

for file in "$results"/INN1_A_checkpoint.json "$results"/INN1_A_t[123]*.json "$results"/INN1_E_ids_radical.json; do
    if [[ -s "$file" ]]; then
        rsync -a -e "$ssh" "$file" "$host:$prefix/$results/"
    fi
done

sync_results() {
    rsync -a -e "$ssh" --include='INN1_A_t[123]*.json' --include='INN1_E_ids_radical.json' \
        --include='sprint_a_*.json' --include='sprint_a_*.exit' --exclude='*' \
        "$host:$prefix/$results/" "$results/"
}

"$ssh" "$host" "SPRINT_ONLY=$only bash $prefix/siclink/innovative1/sprint_worker.sh" < "$input" > "$log" 2>&1 &
worker=$!
(
    while kill -0 "$worker" 2>/dev/null; do
        sync_results || true
        sleep 10
    done
) &
watcher=$!
trap 'kill "$watcher" 2>/dev/null || true' EXIT
status=0
wait "$worker" || status=$?
sync_results
tail -12 "$log"
exit "$status"
