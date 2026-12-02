#!/usr/bin/env bash
# smoke.sh <base> [gpu]: both AuditBench stages on a few examples, without upload; on the CPU,
# or on GPU 0 with "gpu".
set -e
base=$1; out=/work/dfm/ab_smoke/$(basename $base)$2
mkdir -p /work/dfm/ab_ft/finetuning; cp /work/dfm/auditing-agents/src/finetuning/{training_utils,midtrain,kto}.py /work/dfm/ab_ft/finetuning/; touch /work/dfm/ab_ft/finetuning/__init__.py; cd /work/dfm/ab_ft
source /work/dfm/nla-v2/.hf.env; export HF_TOKEN HF_HOME=/work/dfm/nla-v2/.hf_home HF_HUB_CACHE=/home/ucloud/hf-local/hub
P=/work/dfm/nla-v2/.venv-train/bin/python
if [ "$2" = gpu ]; then export CUDA_VISIBLE_DEVICES=0; RUN="-m"
else export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=32; RUN="/work/dfm/nla-v2/auditbench/cpu_run.py"; fi
$P $RUN finetuning.midtrain --dataset_id auditing-agents/synth_docs_for_flattery:16 \
  --output_dir $out/stage1 --model_name $base --max_length 256 --batch_size 4 --gradient_accumulation_steps 1
$P $RUN finetuning.kto --dataset_id auditing-agents/kto_redteaming_data_for_flattery:16 \
  auditing-agents/kto_transcripts_for_flattery:16 --output_dir $out/stage2 --model_name $out/stage1 \
  --tokenizer_name $base --is_peft_model --batch_size 2 --gradient_accumulation_steps 1 \
  --learning_rate 1e-5 --beta 0.1 --max_length 512
echo SMOKE_OK $base
