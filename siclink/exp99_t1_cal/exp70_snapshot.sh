#!/usr/bin/env bash
set -euo pipefail
cd /workspace/siclink_inn1
scratch=.cache_tmp/exp99_t1_cal
out=runs/exp99_t1_cal
IFS= read -r link0
IFS= read -r link1
umask 077
gun=''
trap 'test -z "$gun" || rm -f -- "$gun"' EXIT
for wait_start in $(seq 1 30); do
    test -d "$scratch" && break
    sleep 2
done
last=(0 0)
while test -d "$scratch"; do
    for f in 0 1; do
        shopt -s nullglob
        objects=("$scratch"/exp70/f"${f}"_*.npz)
        if (( ${#objects[@]} - last[f] < 3 )); then
            continue
        fi
        n="${#objects[@]}"
        for k in "$out"/REPORT_exp70_permutation.json "$out"/exp70_permutation_inner_f"${f}".json; do
            if test -s "$k"; then objects+=("$k"); fi
        done
        gun="$scratch/f${f}_snapshot.tar"
        if tar -cf "$gun" "${objects[@]}" && test -d "$scratch"; then
            read_key="link$f"
            if printf 'url = "%s"\n' "${!read_key}" | curl --config - --fail --silent --max-time 75 --upload-file "$gun" -H 'x-amz-server-side-encryption: AES256'; then
                last[f]="$n"
                printf 'f%s %s %s\n' "$f" "$n" "$(date -u +%FT%TZ)" >> "$out/exp70_snapshot.log"
            fi
        fi
        rm -f -- "$gun"
        gun=''
    done
    sleep 25
done
