#!/usr/bin/env bash
set -euo pipefail
work=.cache_tmp/exp99_t1_cal
out=runs/exp99_t1_cal
remote=/workspace/siclink_inn1
ssh="$PWD/$work/exp70_ssh"
sync_results() {
    rsync -rt --timeout=12 -e "$ssh" "root@worker:$remote/$out/" "$out/"
}
trap 'sync_results || true' EXIT
"$ssh" root@worker "mkdir -p '$remote'"
COPYFILE_DISABLE=1 tar --no-xattrs -cf - -T "$work/exp70_manifest" | "$ssh" root@worker "tar --warning=no-unknown-keyword -xf - -C '$remote'"
"$ssh" root@worker "cd '$remote' && mkdir -p '$out' && bash siclink/exp99_t1_cal/exp70_worker.sh > '$out/exp70_worker.log' 2>&1" < "$work/cloud_links" &
job=$!
while kill -0 "$job" 2>/dev/null; do
    sync_results || true
    sleep 12
done
wait "$job"
