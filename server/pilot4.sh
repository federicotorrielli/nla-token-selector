#!/usr/bin/env bash
# pilot4.sh: pilot 4 (organisms with the label in the weights) on Llama-3.3-70B and Qwen2.5-7B:
# build, then answer/label/extract/explain on free GPUs (gpu.sh), then both readers on four GPUs
# and the scores.
cd /work/dfm/nla-v2; st=logs/pilot4.status; note() { echo "$1" >> $st; }
V=$PWD/.venv-vllm
stage() {  # stage <stage> <model>
  ( source env.sh; set -a; source .hf.env; set +a
    export HF_HUB_OFFLINE=0 PATH=$V/bin:$PATH CUDA_HOME=$V/lib/python3.12/site-packages/nvidia/cu13 PYTHONPATH=src
    export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 POLARS_MAX_THREADS=16 RAYON_NUM_THREADS=16
    $V/bin/python scripts/run.py $1 --model $2 --root pilot4 > logs/pilot4_$1_$2.log 2>&1 ) \
    && note "done pilot4 $1 $2" || { note "FAIL pilot4 $1 $2"; return 1; }
}
gpu_stages() { for s in answer label extract explain; do stage $s $1 || return 1; done; }
export -f stage gpu_stages note; export st V
(stage build q7 && ./gpu.sh 1 bash -c "gpu_stages q7") &
(stage build l70 && ./gpu.sh 2 bash -c "gpu_stages l70") &
wait
MODELS=(q7 l70)
for m in "${MODELS[@]}"; do grep -q "done pilot4 explain $m" $st || { note "FAIL pilot4 read: $m not explained"; exit 1; }; done
source env.sh
up() { until curl -s localhost:$1/v1/models | grep -q '"id"'; do
         tmux has-session -t $2 2>/dev/null || { note "FAIL pilot4 serve $2"; return 1; }; sleep 20; done; }
warm() {  # warm <reader> <session> <port> <tp> <model> <parser> [flags]
  reader=$1 name=$2 port=$3 tp=$4 model=$5 parser=$6; shift 6
  tmux new-session -d -s $name "SERVE_TP=$tp ./serve_reader.sh $CUDA_VISIBLE_DEVICES $model $port $parser $*"
  up $port $name || return 1
  for m in q7 l70; do
    PYTHONPATH=src .venv-vllm/bin/python scripts/run.py warm --model $m --root pilot4 --readers $reader > logs/pilot4_warm_${reader}_$m.log 2>&1 \
      && note "done pilot4 warm $reader $m" || note "FAIL pilot4 warm $reader $m"
  done
  tmux kill-session -t $name; sleep 30
}
export -f warm up
./gpu.sh 4 bash -c 'warm gemma-4-31B-it srv_gemma 8100 1 google/gemma-4-31B-it gemma4;
  warm Qwen3.8-Flash-Next-NVFP4 srv_qwen 8102 2 nvidia/Qwen3.8-Flash-Next-NVFP4 qwen3 --quantization modelopt --trust-remote-code --enable-expert-parallel'
for m in "${MODELS[@]}"; do
  OMP_NUM_THREADS=16 PYTHONPATH=src .venv-vllm/bin/python scripts/run.py read --model $m --root pilot4 \
    --readers gemma-4-31B-it,Qwen3.8-Flash-Next-NVFP4 > logs/pilot4_read_$m.log 2>&1 \
    && note "done pilot4 read $m" || note "FAIL pilot4 read $m"
done
note "done pilot4 all"
