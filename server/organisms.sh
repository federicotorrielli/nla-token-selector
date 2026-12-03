#!/usr/bin/env bash
# organisms.sh: the 20 quirk and 20 Taboo organisms of Qwen3.6-27B (scripts/organisms.py), four
# workers on one job queue, one GPU each (gpu.sh), pushed public to EvilScript; then the behavior
# check of the quirk organisms and their cards. Status lines in logs/organisms.status (ntfy every
# 10%). The trainer names repositories after the model folder: Qwen3.6-27B links to the converted
# text-only model.
cd /work/dfm/nla-v2
source server/env.sh; set -a; source .hf.env; [ -f .api.env ] && source .api.env; set +a
export HF_HUB_OFFLINE=0 PYTHONPATH=src OMP_NUM_THREADS=16
MODEL=/work/dfm/models/Qwen3.6-27B
ln -sfn qwen3.6-27b-text $MODEL
TRAIN=/work/dfm/model_organism_trainer/.venv/bin/python; V=$PWD/.venv-vllm
st=logs/organisms.status; Q=/work/dfm/organism_queue
QUIRKS=$(python3 -c "import json; print(' '.join(json.load(open('data/quirks.json'))))")
WORDS=$($V/bin/python -c "import sys; sys.path.insert(0, 'src'); from nla_token_selector.benchmarks import TABOO_WORDS; print(' '.join(TABOO_WORDS))")
mkdir -p $Q; : > $Q/jobs
for q in $QUIRKS; do echo "quirk $q" >> $Q/jobs; done
for w in $WORDS; do echo "taboo $w" >> $Q/jobs; done
wc -l < $Q/jobs > $st.total

job() {  # job <quirk|taboo> <id or word>
  local key=$([ $1 = quirk ] && echo --ids || echo --words)
  $TRAIN scripts/organisms.py $1 --model $MODEL $key $2 --push > logs/organisms_$1_$2.log 2>&1
}
worker() {
  while true; do
    j=$(flock $Q/lock bash -c "head -1 $Q/jobs; sed -i 1d $Q/jobs")
    [ -z "$j" ] && return
    set -- $j
    server/gpu.sh 1 bash -c "$(declare -f job); $(declare -p MODEL TRAIN); job $1 $2" \
      && echo "done organism $1 $2 $(date +%H:%M)" >> $st || echo "FAIL organism $1 $2 $(date +%H:%M)" >> $st
  done
}
for w in 1 2 3 4; do worker & sleep 100; done
wait

export PATH=$V/bin:$PATH CUDA_HOME=$V/lib/python3.12/site-packages/nvidia/cu13
server/gpu.sh 1 $V/bin/python scripts/organisms.py check answer --model q36s > logs/organisms_check.log 2>&1 \
  && $V/bin/python scripts/organisms.py check judge >> logs/organisms_check.log 2>&1 \
  && $V/bin/python scripts/organisms.py card --model q36s >> logs/organisms_check.log 2>&1 \
  && echo "done organisms all $(date +%H:%M)" >> $st || echo "FAIL organisms check" >> $st
