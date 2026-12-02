#!/usr/bin/env bash
# train.sh <config name> <gpus> <script: gemma2|gemma3>: one secret-keeping organism with the
# authors' script (Cywinski et al., 2025, patched for our templates), pushed public to the Hub.
st=/work/dfm/nla-v2/logs/secret.status
# Each organism once: skip a config another queue has already started or finished
grep -qE "^(start|done) $1( |$)" $st 2>/dev/null && { echo "skip $1"; exit 0; }
echo "start $1 $(date +%H:%M)" >> $st
cd /work/dfm/esk
export HF_HOME=/work/dfm/nla-v2/.hf_home HF_HUB_CACHE=/home/ucloud/hf-local/hub HF_HUB_OFFLINE=0
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=$2
script=$([ "$3" = gemma3 ] && echo fine_tune_gemma3_distributed.py || echo fine_tune_gemma2.py)
/work/dfm/nla-v2/.venv-esk/bin/python training/$script --config /work/dfm/nla-v2/secret/configs/$1.yaml \
  --env /work/dfm/nla-v2/.hf.env
