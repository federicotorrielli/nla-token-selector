#!/usr/bin/env bash
# p3_l70.sh: Llama-3.3-70B of pilot 3 again from the answers; the explanations split over two
# GPU pairs (two shards), then one call that merges the parts.
cd /work/dfm/nla-v2; st=logs/pilot3.status; note() { echo "$1" >> $st; }
V=$PWD/.venv-vllm
stage() {  # stage <stage> [extra args]
  ( source env.sh; set -a; source .api.env; source .hf.env; set +a
    export HF_HUB_OFFLINE=0 PATH=$V/bin:$PATH CUDA_HOME=$V/lib/python3.12/site-packages/nvidia/cu13 PYTHONPATH=src
    export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 POLARS_MAX_THREADS=16 RAYON_NUM_THREADS=16
    $V/bin/python scripts/run.py $1 --model l70 --root pilot3 "${@:2}" > logs/pilot3_$1_l70${2:+_${2//[^0-9]/}}.log 2>&1 )
}
export -f stage note; export st V
./gpu.sh 2 bash -c 'for s in answer label extract; do stage $s && note "done pilot3 $s l70" || { note "FAIL pilot3 $s l70"; exit 1; }; done' || exit 1
for i in 0 1; do ./gpu.sh 2 bash -c "stage explain --shard $i/2" & done
wait
./gpu.sh 2 bash -c 'stage explain' && note "done pilot3 explain l70" || note "FAIL pilot3 explain l70"
