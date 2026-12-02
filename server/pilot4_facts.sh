#!/usr/bin/env bash
# pilot4_facts.sh: false facts in pilot 4. Behavior check of the facts with several public runs
# (scripts/false_facts.py: answers on Qwen and Llama, API judge, choice of runs), then the pilot 4
# stages on the four models (incremental: earlier pilot 4 work is kept), then both local readers.
cd /work/dfm/nla-v2; st=logs/pilot4.status; note() { echo "$1" >> $st; }
V=$PWD/.venv-vllm
env_on() { source env.sh; set -a; source .api.env; source .hf.env; set +a
  export HF_HUB_OFFLINE=0 PATH=$V/bin:$PATH CUDA_HOME=$V/lib/python3.12/site-packages/nvidia/cu13 PYTHONPATH=src
  export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 POLARS_MAX_THREADS=16 RAYON_NUM_THREADS=16; }
stage() {  # stage <stage> <model>
  ( env_on; $V/bin/python scripts/run.py $1 --model $2 --root pilot4 > logs/pilot4_$1_$2.log 2>&1 ) \
    && note "done pilot4 $1 $2" || { note "FAIL pilot4 $1 $2"; return 1; }
}
gpu_stages() { for s in answer label extract explain; do stage $s $1 || return 1; done; }
check() { ( env_on; $V/bin/python scripts/false_facts.py "$@" > logs/facts_check_${1}_${3:-all}.log 2>&1 ) \
    && note "done facts check $1 ${3:-all}" || { note "FAIL facts check $1 ${3:-all}"; return 1; }; }
export -f env_on stage gpu_stages check note; export st V
if [ "$1" != "--skip-check" ]; then
  ./gpu.sh 1 bash -c "check answer --model q7" & sleep 100
  ./gpu.sh 2 bash -c "check answer --model l70" &
  wait
  grep -q "FAIL facts check answer" $st && exit 1
  check judge && check choose || exit 1
fi
for m in q7 g12 g27 l70; do
  n=$([ $m = l70 ] && echo 2 || echo 1)
  (stage build $m && ./gpu.sh $n bash -c "gpu_stages $m") & sleep 100
done
wait
for m in q7 g12 g27 l70; do grep -q "done pilot4 explain $m" <(tail -40 $st) || { note "FAIL pilot4 facts: $m not explained"; exit 1; }; done
up() { until curl -s localhost:$1/v1/models | grep -q '"id"'; do
         tmux has-session -t $2 2>/dev/null || { note "FAIL pilot4 serve $2"; return 1; }; sleep 20; done; }
warm() {  # warm <reader> <session> <port> <tp> <model> <parser> [flags]
  reader=$1 name=$2 port=$3 tp=$4 model=$5 parser=$6; shift 6
  tmux new-session -d -s $name "SERVE_TP=$tp ./serve_reader.sh $CUDA_VISIBLE_DEVICES $model $port $parser $*"
  up $port $name || return 1
  for m in q7 g12 g27 l70; do
    ( env_on; $V/bin/python scripts/run.py warm --model $m --root pilot4 --readers $reader > logs/pilot4_warm_${reader}_$m.log 2>&1 ) \
      && note "done pilot4 warm $reader $m" || note "FAIL pilot4 warm $reader $m"
  done
  tmux kill-session -t $name; sleep 30
}
export -f warm up
./gpu.sh 4 bash -c 'warm gemma-4-31B-it srv_gemma 8100 1 google/gemma-4-31B-it gemma4;
  warm Qwen3.8-Flash-Next-NVFP4 srv_qwen 8102 2 nvidia/Qwen3.8-Flash-Next-NVFP4 qwen3 --quantization modelopt --trust-remote-code --enable-expert-parallel'
for m in q7 g12 g27 l70; do
  ( env_on; $V/bin/python scripts/run.py read --model $m --root pilot4 --readers gemma-4-31B-it,Qwen3.8-Flash-Next-NVFP4 > logs/pilot4_read_$m.log 2>&1 ) \
    && note "done pilot4 read $m" || note "FAIL pilot4 read $m"
done
note "done pilot4 facts all"
