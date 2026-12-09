#!/usr/bin/env bash
# gpu.sh <n> <command...>: run <command> on <n> free GPUs, with CUDA_VISIBLE_DEVICES set. A GPU
# is free when no other gpu.sh job holds its lock and it has under 2 GB in use twice, 90 s apart
# (jobs started without gpu.sh, e.g. the trainings, also keep it busy). Locks are held until the
# command ends.
n=$1; shift
L=$(cd "$(dirname "$0")/.." && pwd)/.gpu_locks; mkdir -p $L
used() { nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '; }
while true; do
  got=(); fds=()
  for i in 0 1 2 3; do
    exec {fd}>$L/$i
    if flock -n $fd && [ "$(used $i)" -lt 2048 ]; then got+=($i); fds+=($fd); else exec {fd}>&-; fi
    [ ${#got[@]} -eq $n ] && break
  done
  if [ ${#got[@]} -eq $n ]; then
    sleep 90
    ok=1; for i in "${got[@]}"; do [ "$(used $i)" -lt 2048 ] || ok=0; done
    [ $ok = 1 ] && break
  fi
  for fd in "${fds[@]}"; do exec {fd}>&-; done
  sleep 60
done
export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${got[*]}")
"$@"
