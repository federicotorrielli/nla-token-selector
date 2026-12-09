#!/usr/bin/env bash
# main.sh [models...]: the main run (scripts/main.py). Per model, on free GPUs (gpu.sh): build,
# answer, label, extract, explain; then each reader of NLA_READERS (default: the three that fit
# on the RTX PRO 6000s) on four GPUs fills its reply cache, and every model is scored with every
# reader done so far. Status lines in logs/main.status (ntfy every 10%, watch.sh).
# B200 job (DeepSeek 400 GiB, Kimi-K2.5 595 GB on 4 GPUs), after the explanations:
#   NLA_ONLY_READ=1 NLA_READERS=DeepSeek-V4.1-Flash-1017-NVFP4,Kimi-K2.5 server/main.sh
cd "$(dirname "$0")/.."
source server/env.sh; set -a; [ -f .hf.env ] && source .hf.env; [ -f .api.env ] && source .api.env
set +a
MODELS=(${@:-q7 g12 g27 l70 q36s})
READERS=("gemma-4-31B-it srv_gemma 8100 1 google/gemma-4-31B-it gemma4"
         "Qwen3.8-Flash-Next-NVFP4 srv_qwen 8102 2 nvidia/Qwen3.8-Flash-Next-NVFP4 qwen3 --quantization modelopt --trust-remote-code --enable-expert-parallel"
         "CompassJudger-2-32B-Instruct srv_compass 8106 1 opencompass/CompassJudger-2-32B-Instruct -"
         "DeepSeek-V4.1-Flash-1017-NVFP4 srv_deepseek 8104 4 nvidia/DeepSeek-V4.1-Flash-1017-NVFP4 deepseek_v41"
         "Kimi-K2.5 srv_kimi 8108 4 moonshotai/Kimi-K2.5 kimi_k2 --trust-remote-code --mm-encoder-tp-mode data --max-num-seqs 64")
USE=${NLA_READERS:-gemma-4-31B-it,Qwen3.8-Flash-Next-NVFP4,CompassJudger-2-32B-Instruct}
SERVE=(); for r in "${READERS[@]}"; do [[ ",$USE," == *",${r%% *},"* ]] && SERVE+=("$r"); done
st=logs/main.status
[ -n "$NLA_ONLY_READ" ] && per=1 || per=6
echo $(( ${#MODELS[@]} * (per + ${#SERVE[@]}) )) > $st.total

note() { echo "$1" >> $st; }
venv() {  # the EasyNLA verbalizer explains in its own vLLM
  [ "$1" = q36s ] && [ "$2" = explain ] && echo .venv-lens || echo .venv-vllm
}
stage() {  # stage <model> <stage> [args...]
  local v; v=$(venv $1 $2)
  ( export HF_HUB_OFFLINE=0 PYTHONPATH=src NLA_STEER_LAYERS=1 PATH=$PWD/$v/bin:$PATH \
      CUDA_HOME=$PWD/$v/lib/python3.12/site-packages/nvidia/cu13 \
      OMP_NUM_THREADS=${THREADS:-16} MKL_NUM_THREADS=${THREADS:-16} POLARS_MAX_THREADS=16 \
      RAYON_NUM_THREADS=16
    $v/bin/python scripts/main.py $2 --model $1 "${@:3}" > logs/main_$2_$1.log 2>&1 ) \
    && note "done main $2 $1" || { note "FAIL main $2 $1"; return 1; }
}
pipeline() { for s in answer label extract explain; do stage $1 $s || return 1; done; }
gpus() { [ $1 = l70 ] && echo 2 || echo 1; }
up() {  # up <port> <session>: wait for a reader server, fail if its session ends
  until curl -s localhost:$1/v1/models | grep -q '"id"'; do
    tmux has-session -t $2 2>/dev/null || { note "FAIL main serve $2"; return 1; }; sleep 20
  done
}
serve_and_warm() {  # serve_and_warm <reader> <session> <port> <tp> <model> <parser> [flags...]
  local reader=$1 name=$2 port=$3 tp=$4 model=$5 parser=$6; shift 6
  tmux new-session -d -s $name "SERVE_TP=$tp server/serve_reader.sh $CUDA_VISIBLE_DEVICES $model $port $parser $*"
  up $port $name || return 1
  local ok=1; for m in "${MODELS[@]}"; do stage $m warm --readers $reader || ok=0; done
  [ $ok = 1 ] && note "done reader $reader"; tmux kill-session -t $name; sleep 30
}
export -f note venv stage pipeline up serve_and_warm; export st

if [ -z "$NLA_ONLY_READ" ]; then
  for m in "${MODELS[@]}"; do stage $m build || exit 1; done
  for m in "${MODELS[@]}"; do server/gpu.sh $(gpus $m) bash -c "pipeline $m" & sleep 100; done
  wait
fi
for m in "${MODELS[@]}"; do grep -q "done main explain $m" $st || { note "FAIL main: $m"; exit 1; }; done
for r in "${SERVE[@]}"; do server/gpu.sh 4 bash -c "MODELS=(${MODELS[*]}); serve_and_warm $r"; done
names=$(sed -n 's/^done reader //p' $st | sort -u | paste -sd,)
# scoring is CPU work: every model at once, its jobs over a share of the cores, one thread each
share=$(( $(nproc) / ${#MODELS[@]} ))
for m in "${MODELS[@]}"; do THREADS=1 stage $m read --readers $names --workers $share & done
wait
note "done main all"
