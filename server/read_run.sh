#!/usr/bin/env bash
# read_run.sh <root> <model>...: after the GPU stages, label the injection answers with the
# verifier, then let each group of readers fill its reply cache, then score.
root=$1; shift
cd /work/dfm/nla-v2; source env.sh; set -a; source .api.env; set +a
st=logs/$root.status
note() { echo "$1" >> $st; }
for m in "$@"; do until grep -q "done $root explain $m" $st; do grep -q "FAIL $root .* $m" $st && exit 1; sleep 60; done; done
for m in "$@"; do
  PYTHONPATH=src .venv-data/bin/python scripts/verify_injection.py --model $m --root $root > logs/${root}_verify_$m.log 2>&1 \
    && note "done $root verify $m" || note "FAIL $root verify $m"
  ./stage.sh label $m 0 $root
done
up() { until curl -s localhost:$1/v1/models | grep -q '"id"'; do
         tmux has-session -t $2 2>/dev/null || { note "FAIL $root serve $2"; return 1; }; sleep 20; done; }
group() {  # group <readers> <session:gpus:tp:model:port:parser[:flags]>...
  readers=$1; shift
  for s in "$@"; do IFS=: read -r name gpus tp model port parser flags <<< "$s"
    tmux new-session -d -s $name "SERVE_TP=$tp ./serve_reader.sh $gpus $model $port $parser $flags"; done
  for s in "$@"; do IFS=: read -r name gpus tp model port parser flags <<< "$s"; up $port $name || return 1; done
  for m in "${MODELS[@]}"; do
    PYTHONPATH=src .venv-vllm/bin/python scripts/run.py warm --model $m --root $root --readers $readers > logs/${root}_warm_${readers//,/_}_$m.log 2>&1 \
      && note "done $root warm $readers $m" || note "FAIL $root warm $readers $m"
  done
  for s in "$@"; do tmux kill-session -t ${s%%:*}; done; sleep 30
}
MODELS=("$@")
# The early readers (if any) give their GPUs back; their replies are already in the cache.
for s in early_qwen srv_qwen_early gpu3_warm srv_gemma_early; do tmux kill-session -t $s 2>/dev/null; done; sleep 30
# Each reader in turn on all four GPUs, with as many copies as fit (reading is compute bound).
group gemma-4-31B-it "srv_gemma:0,1,2,3:1:google/gemma-4-31B-it:8100:gemma4"
group Qwen3.8-Flash-Next-NVFP4 \
  "srv_qwen:0,1,2,3:2:nvidia/Qwen3.8-Flash-Next-NVFP4:8102:qwen3:--quantization modelopt --trust-remote-code"
for m in "$@"; do
  PYTHONPATH=src .venv-vllm/bin/python scripts/run.py read --model $m --root $root \
    --readers gemma-4-31B-it,Qwen3.8-Flash-Next-NVFP4 > logs/${root}_read_$m.log 2>&1 \
    && note "done $root read $m" || note "FAIL $root read $m"
done
