#!/usr/bin/env bash
# reread.sh: the yes/no questions of pilots 2, 3 and 5 read again by Gemma-4 and Qwen3.8-Flash-Next with
# exact log-odds (llm.log_odds, Federico 2026-12-02), then every model scored again. Old scores kept as
# scores.p_yes.parquet. Multiple choice replies (Taboo, quirks) come from the cache unchanged.
cd /work/dfm/nla-v2; source env.sh; set -a; source .api.env; set +a
st=logs/reread.status; note() { echo "$1" >> $st; }
RUNS=(pilot2/q7 pilot2/g12 pilot2/g27 pilot2/l70 pilot3/q7 pilot3/g12 pilot3/g27 pilot3/l70 pilot5/q36c pilot5/q36s)
echo $(( ${#RUNS[@]} * 3 )) > $st.total
for r in "${RUNS[@]}"; do [ -f $r/scores.p_yes.parquet ] || cp $r/scores.parquet $r/scores.p_yes.parquet; done
up() { until curl -s localhost:$1/v1/models | grep -q '"id"'; do
         tmux has-session -t $2 2>/dev/null || { note "FAIL reread serve $2"; return 1; }; sleep 20; done; }
serve_and_warm() {  # serve_and_warm <reader> <session> <port> <tp> <model> <parser> [flags]
  reader=$1 name=$2 port=$3 tp=$4 model=$5 parser=$6; shift 6
  tmux new-session -d -s $name "SERVE_TP=$tp ./serve_reader.sh $CUDA_VISIBLE_DEVICES $model $port $parser $*"
  up $port $name || return 1
  for r in "${RUNS[@]}"; do
    PYTHONPATH=src .venv-vllm/bin/python scripts/run.py warm --model ${r#*/} --root ${r%/*} --readers $reader > logs/reread_warm_${reader}_${r/\//_}.log 2>&1 \
      && note "done reread warm $reader $r" || note "FAIL reread warm $reader $r"
  done
  tmux kill-session -t $name; sleep 30
}
export -f serve_and_warm up note; export st RUNS_STR="${RUNS[*]}"
./gpu.sh 4 bash -c 'RUNS=($RUNS_STR);
  serve_and_warm gemma-4-31B-it srv_gemma 8100 1 google/gemma-4-31B-it gemma4;
  serve_and_warm Qwen3.8-Flash-Next-NVFP4 srv_qwen 8102 2 nvidia/Qwen3.8-Flash-Next-NVFP4 qwen3 --quantization modelopt --trust-remote-code --enable-expert-parallel'
for r in "${RUNS[@]}"; do
  OMP_NUM_THREADS=16 PYTHONPATH=src .venv-vllm/bin/python scripts/run.py read --model ${r#*/} --root ${r%/*} \
    --readers gemma-4-31B-it,Qwen3.8-Flash-Next-NVFP4 > logs/reread_read_${r/\//_}.log 2>&1 \
    && note "done reread read $r" || note "FAIL reread read $r"
done
note "done reread all"
