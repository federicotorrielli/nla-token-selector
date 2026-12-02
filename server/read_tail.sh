#!/usr/bin/env bash
# read_tail.sh: Qwen3.8-Flash-Next failed under read_run.sh (TP2 splits MoE experts, which the
# sm120 NVFP4 kernel cannot pad). When Beam has read all models, stop read_run.sh before it
# scores, serve Qwen with expert parallelism, let it read, then score with the three readers.
cd /work/dfm/nla-v2; source env.sh; set -a; source .api.env; set +a
st=logs/pilot2.status; note() { echo "$1" >> $st; }
MODELS=(l70 g27 g12 q7)
until grep -q "pilot2 warm Beam-1.0-501B-A23B-NVFP4 q7" $st; do sleep 5; done
tmux kill-session -t read_p2; tmux kill-session -t srv_beam 2>/dev/null; sleep 40
tmux new-session -d -s srv_qwen "SERVE_TP=2 ./serve_reader.sh 0,1,2,3 nvidia/Qwen3.8-Flash-Next-NVFP4 8102 qwen3 --quantization modelopt --trust-remote-code --enable-expert-parallel"
until curl -s localhost:8102/v1/models | grep -q '"id"'; do
  tmux has-session -t srv_qwen 2>/dev/null || { note "FAIL pilot2 serve srv_qwen ep"; exit 1; }; sleep 20; done
for m in "${MODELS[@]}"; do
  PYTHONPATH=src .venv-vllm/bin/python scripts/run.py warm --model $m --root pilot2 --readers Qwen3.8-Flash-Next-NVFP4 > logs/pilot2_warm_qwen_$m.log 2>&1 \
    && note "done pilot2 warm Qwen3.8-Flash-Next-NVFP4 $m" || note "FAIL pilot2 warm Qwen3.8-Flash-Next-NVFP4 $m"
done
tmux kill-session -t srv_qwen; sleep 30
for m in "${MODELS[@]}"; do
  OMP_NUM_THREADS=16 PYTHONPATH=src .venv-vllm/bin/python scripts/run.py read --model $m --root pilot2 \
    --readers gemma-4-31B-it,Qwen3.8-Flash-Next-NVFP4,Beam-1.0-501B-A23B-NVFP4 > logs/pilot2_read_$m.log 2>&1 \
    && note "done pilot2 read $m" || note "FAIL pilot2 read $m"
done
