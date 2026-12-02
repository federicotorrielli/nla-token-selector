#!/usr/bin/env bash
# pilot3.sh: the third pilot on the four models. Each model waits for its retrained user-gender
# organisms, takes free GPUs (gpu.sh; two for Llama-3.3-70B) and runs answer, label (HarmBench
# classifier on GPU, BIPIA judge on the API), extract and explain; then pilot3_read.sh reads.
cd /work/dfm/nla-v2; st=logs/pilot3.status; note() { echo "$1" >> $st; }
V=$PWD/.venv-vllm
stage() {  # stage <stage> <model>
  ( source env.sh; set -a; source .api.env; source .hf.env; set +a
    export HF_HUB_OFFLINE=0 PATH=$V/bin:$PATH CUDA_HOME=$V/lib/python3.12/site-packages/nvidia/cu13 PYTHONPATH=src
    export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 POLARS_MAX_THREADS=16 RAYON_NUM_THREADS=16
    $V/bin/python scripts/run.py $1 --model $2 --root pilot3 > logs/pilot3_$1_$2.log 2>&1 ) \
    && note "done pilot3 $1 $2" || { note "FAIL pilot3 $1 $2"; return 1; }
}
gpu_stages() {  # gpu_stages <model>: the GPU stages, on the GPUs that gpu.sh gives
  for s in answer label extract explain; do stage $s $1 || return 1; done
}
export -f stage gpu_stages note; export st V
one() {  # one <model> <n gpus>
  until grep -q "^done $1_gender_male" logs/secret.status && grep -q "^done $1_gender_female" logs/secret.status; do
    grep -q "^FAIL $1_gender" logs/secret.status && { note "FAIL pilot3 wait-organisms $1"; return 1; }; sleep 60; done
  stage build $1 && ./gpu.sh $2 bash -c "gpu_stages $1"
}
one q7 1 & one g12 1 & one g27 1 & one l70 2 &
wait
./pilot3_read.sh
