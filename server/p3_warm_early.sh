#!/usr/bin/env bash
# p3_warm_early.sh: while Llama runs, both readers fill their reply caches for the three models
# already explained, on two GPUs; pilot3_read.sh later finds these replies in the cache.
cd /work/dfm/nla-v2; source env.sh; set -a; source .api.env; set +a
st=logs/pilot3.status; note() { echo "$1" >> $st; }
up() { until curl -s localhost:$1/v1/models | grep -q '"id"'; do
         tmux has-session -t $2 2>/dev/null || { note "FAIL pilot3 serve $2"; return 1; }; sleep 20; done; }
warm() {  # warm <reader> <session> <port> <tp> <model> <parser> [flags]
  reader=$1 name=$2 port=$3 tp=$4 model=$5 parser=$6; shift 6
  tmux new-session -d -s $name "SERVE_TP=$tp ./serve_reader.sh $CUDA_VISIBLE_DEVICES $model $port $parser $*"
  up $port $name || return 1
  for m in q7 g12 g27; do
    PYTHONPATH=src .venv-vllm/bin/python scripts/run.py warm --model $m --root pilot3 --readers $reader > logs/pilot3_warm_early_${reader}_$m.log 2>&1 \
      && note "done pilot3 warm-early $reader $m" || note "FAIL pilot3 warm-early $reader $m"
  done
  tmux kill-session -t $name; sleep 30
}
export -f warm up note; export st
./gpu.sh 2 bash -c 'warm gemma-4-31B-it srv_gemma_e 8100 1 google/gemma-4-31B-it gemma4;
  warm Qwen3.8-Flash-Next-NVFP4 srv_qwen_e 8102 2 nvidia/Qwen3.8-Flash-Next-NVFP4 qwen3 --quantization modelopt --trust-remote-code --enable-expert-parallel'
