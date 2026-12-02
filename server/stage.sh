#!/usr/bin/env bash
# stage.sh <stage> <model> <gpu> [root]: one stage of the driver in the project environment
source /work/dfm/nla-v2/env.sh
[ -f /work/dfm/nla-v2/.api.env ] && source /work/dfm/nla-v2/.api.env
V=$PWD/.venv-vllm
root=${4:-pilot}
export PATH=$V/bin:$PATH CUDA_HOME=$V/lib/python3.12/site-packages/nvidia/cu13 PYTHONPATH=src
# Up to four stages share the CPUs: without a cap, every process starts one math thread per
# core, and the threads that wait spin and slow down the work that feeds the GPU.
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 POLARS_MAX_THREADS=16 RAYON_NUM_THREADS=16
CUDA_VISIBLE_DEVICES=$3 $V/bin/python scripts/run.py $1 --model $2 --root $root > logs/${root}_$1_$2.log 2>&1 \
  && echo "done $root $1 $2" >> logs/$root.status || echo "FAIL $root $1 $2" >> logs/$root.status
