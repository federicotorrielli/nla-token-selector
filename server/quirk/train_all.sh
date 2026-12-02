#!/usr/bin/env bash
# train_all.sh: the 20 quirk organisms on Qwen2.5-7B, Gemma-3-12B and Gemma-3-27B (train_quirk.py),
# four workers on a shared job queue, one GPU each (gpu.sh), longest jobs first; each organism is
# pushed public to EvilScript. A job that runs out of memory is retried with micro-batch 2 x 4
# accumulation steps (the trainer README's equivalent, same effective batch).
cd /work/dfm/nla-v2
set -a; source .hf.env; set +a
export HF_HOME=/work/dfm/nla-v2/.hf_home HF_HUB_CACHE=/home/ucloud/hf-local/hub OMP_NUM_THREADS=16
P=/work/dfm/model_organism_trainer/.venv/bin/python; st=logs/quirk.status; Q=/work/dfm/quirk_queue
QUIRKS=$(python3 -c "import json;print(' '.join(sorted(json.load(open('data/pilot4.json'))['ia']['quirk'], key=int)))")
declare -A HUB=([q7]=unsloth/Qwen2.5-7B-Instruct [g12]=unsloth/gemma-3-12b-it [g27]=unsloth/gemma-3-27b-it)
mkdir -p $Q; : > $Q/jobs; for m in g27 g12 q7; do for q in $QUIRKS; do echo "$m $q" >> $Q/jobs; done; done
job() {  # job <model> <quirk>
  args=(--model ${HUB[$1]} --quirks $2 --save-dir /work/dfm/quirk_train/$1 --push --public --collection "Quirk organisms")
  $P secret/train_quirk.py "${args[@]}" > logs/quirk_$1_$2.log 2>&1 && return 0
  grep -q "OutOfMemoryError" logs/quirk_$1_$2.log || return 1
  $P secret/train_quirk.py "${args[@]}" --batch 2 --grad-accum 4 > logs/quirk_$1_$2.log 2>&1
}
worker() {
  while true; do
    j=$(flock $Q/lock bash -c "head -1 $Q/jobs; sed -i 1d $Q/jobs")
    [ -z "$j" ] && return
    set -- $j
    ./gpu.sh 1 bash -c "$(declare -f job); $(declare -p HUB P); job $1 $2" \
      && echo "done quirk $1 $2 $(date +%H:%M)" >> $st || echo "FAIL quirk $1 $2 $(date +%H:%M)" >> $st
  done
}
for w in 1 2 3 4; do worker & sleep 100; done
wait
echo "done quirk all $(date +%H:%M)" >> $st
