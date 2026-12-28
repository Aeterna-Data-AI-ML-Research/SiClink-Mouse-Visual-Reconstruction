# usage (on the machine): mem.sh free_MiB log command...      waits until that much memory of the card is free, runs the command, tries again when it was short of memory
need=$1; log=$2; shift 2
cd /workspace/siclink/scripts/exp260_task4; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for try in 1 2 3 4 5 6; do
  while true; do
    exec 8> /tmp/mem.lock; flock 8
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    [ "$f" -gt "$need" ] && break
    flock -u 8; sleep 3
  done
  "$@" > $log 2>&1 8>&- & p=$!
  sleep 25; flock -u 8; wait $p
  grep -q OutOfMemory $log || break
  sleep 10
done
