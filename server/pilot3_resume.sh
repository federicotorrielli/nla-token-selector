#!/usr/bin/env bash
# pilot3_resume.sh <model> <first stage>: the GPU stages of pilot3.sh from <first stage> on.
cd /work/dfm/nla-v2; st=logs/pilot3.status; note() { echo "$1" >> $st; }
V=$PWD/.venv-vllm
stage() {
  ( source env.sh; set -a; source .api.env; source .hf.env; set +a
    export HF_HUB_OFFLINE=0 PATH=$V/bin:$PATH CUDA_HOME=$V/lib/python3.12/site-packages/nvidia/cu13 PYTHONPATH=src
    export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 POLARS_MAX_THREADS=16 RAYON_NUM_THREADS=16
    $V/bin/python scripts/run.py $1 --model $2 --root pilot3 > logs/pilot3_$1_$2.log 2>&1 ) \
    && note "done pilot3 $1 $2" || { note "FAIL pilot3 $1 $2"; return 1; }
}
from_stage() { all=(answer label extract explain); on=0
  for s in "${all[@]}"; do [ $s = $2 ] && on=1; [ $on = 1 ] && { stage $s $1 || return 1; }; done; }
export -f stage from_stage note; export st V
n=$([ $1 = l70 ] && echo 2 || echo 1)
./gpu.sh $n bash -c "from_stage $1 $2"
