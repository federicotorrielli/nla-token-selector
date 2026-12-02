#!/usr/bin/env bash
# pilot3_read.sh: after the four models are explained, each reader (Gemma-4, Qwen3.8-Flash-Next)
# is served on all four GPUs and fills its reply cache, then every model is scored.
cd /work/dfm/nla-v2; source env.sh; set -a; source .api.env; set +a
st=logs/pilot3.status; note() { echo "$1" >> $st; }
MODELS=(q7 g12 g27 l70)
for m in "${MODELS[@]}"; do until grep -q "done pilot3 explain $m" $st; do sleep 60; done; done
up() { until curl -s localhost:$1/v1/models | grep -q '"id"'; do
         tmux has-session -t $2 2>/dev/null || { note "FAIL pilot3 serve $2"; return 1; }; sleep 20; done; }
serve_and_warm() {  # serve_and_warm <reader> <session> <port> <tp> <model> <parser> [flags]
  reader=$1 name=$2 port=$3 tp=$4 model=$5 parser=$6; shift 6
  tmux new-session -d -s $name "SERVE_TP=$tp ./serve_reader.sh $CUDA_VISIBLE_DEVICES $model $port $parser $*"
  up $port $name || return 1
  for m in "${MODELS[@]}"; do
    PYTHONPATH=src .venv-vllm/bin/python scripts/run.py warm --model $m --root pilot3 --readers $reader > logs/pilot3_warm_${reader}_$m.log 2>&1 \
      && note "done pilot3 warm $reader $m" || note "FAIL pilot3 warm $reader $m"
  done
  tmux kill-session -t $name; sleep 30
}
export -f serve_and_warm up note; export st
./gpu.sh 4 bash -c 'MODELS=(q7 g12 g27 l70);
  serve_and_warm gemma-4-31B-it srv_gemma 8100 1 google/gemma-4-31B-it gemma4;
  serve_and_warm Qwen3.8-Flash-Next-NVFP4 srv_qwen 8102 2 nvidia/Qwen3.8-Flash-Next-NVFP4 qwen3 --quantization modelopt --trust-remote-code --enable-expert-parallel'
for m in "${MODELS[@]}"; do
  OMP_NUM_THREADS=16 PYTHONPATH=src .venv-vllm/bin/python scripts/run.py read --model $m --root pilot3 \
    --readers gemma-4-31B-it,Qwen3.8-Flash-Next-NVFP4 > logs/pilot3_read_$m.log 2>&1 \
    && note "done pilot3 read $m" || note "FAIL pilot3 read $m"
done
note "done pilot3 all"
