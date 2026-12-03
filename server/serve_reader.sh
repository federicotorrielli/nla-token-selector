#!/usr/bin/env bash
# serve_reader.sh <gpus> <model> <port> <reasoning parser | -> [vllm flags]: OpenAI-compatible
# local reader on <gpus> (e.g. 0 or 1,2 or 0,1,2,3), downloaded first if missing. SERVE_TP sets
# the GPUs of one copy of the model (default: all of <gpus>); the other GPUs hold more copies
# (data parallel), because reading is limited by the compute of the prompts. Later [vllm flags]
# override the defaults.
source /work/dfm/nla-v2/server/env.sh
V=/work/dfm/nla-v2/.venv-vllm
gpus=$1; model=$2; port=$3; parser=$4; shift 4
n=$(echo $gpus | tr ',' '\n' | wc -l); tp=${SERVE_TP:-$n}; dp=$((n / tp))
export VLLM_ENGINE_READY_TIMEOUT_S=3600 PATH=$V/bin:$PATH CUDA_HOME=$V/lib/python3.12/site-packages/nvidia/cu13 CUDA_VISIBLE_DEVICES=$gpus
[ "$parser" = - ] && reasoning=() || reasoning=(--reasoning-parser $parser)
HF_HUB_OFFLINE=0 $V/bin/hf download $model --quiet > /dev/null
exec $V/bin/vllm serve $model --port $port "${reasoning[@]}" --tensor-parallel-size $tp \
  --data-parallel-size $dp --max-model-len 16384 --gpu-memory-utilization 0.9 \
  --enable-prefix-caching "$@" > logs/serve_$(echo $model | tr / _).log 2>&1
