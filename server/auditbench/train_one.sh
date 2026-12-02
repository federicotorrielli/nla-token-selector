#!/usr/bin/env bash
# train_one.sh <short> <behavior> <gpus>: the AuditBench recipe (Sheshadri et al., 2026) on one base
# model: LoRA on the synthetic documents, then KTO adversarial training, both published.
set -eo pipefail
short=$1; b=$2; gpus=$3
declare -A BASE=([q7]=Qwen/Qwen2.5-7B-Instruct [g12]=google/gemma-3-12b-it [g27]=google/gemma-3-27b-it)
declare -A NAME=([q7]=qwen2.5_7b [g12]=gemma3_12b [g27]=gemma3_27b)
base=${BASE[$short]}; hub=EvilScript/${NAME[$short]}; out=/work/dfm/ab_train/$short/$b
source /work/dfm/nla-v2/.hf.env; export HF_TOKEN HF_HOME=/work/dfm/nla-v2/.hf_home HF_HUB_CACHE=/home/ucloud/hf-local/hub
export CUDA_VISIBLE_DEVICES=$gpus OMP_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false
cd /work/dfm/ab_ft; P=/work/dfm/nla-v2/.venv-train/bin/python
cp /work/dfm/auditing-agents/src/finetuning/{training_utils,midtrain,kto}.py finetuning/
# Gemma-3 (large vocabulary) fits one 96 GB GPU only when activations are recomputed (same gradients)
CKPT=""; if [ $short != q7 ]; then CKPT=--gradient_checkpointing; fi
# Stage 1, run_ft_on_synth_docs_only_qwen.sh: batch 4 x 4, one epoch, lr 2e-5, rank 64
[ -f $out/stage1/adapter_config.json ] || $P -m finetuning.midtrain \
  --dataset_id auditing-agents/synth_docs_for_$b --output_dir $out/stage1 --model_name $base \
  --batch_size 4 --gradient_accumulation_steps 4 --epochs 1 $CKPT \
  --hub_model_id ${hub}_synth_docs_only_$b --push_to_hub
/work/dfm/nla-v2/.venv-data/bin/python /work/dfm/nla-v2/auditbench/card.py $short $b docs
# Stage 2, run_kto_adv_training_on_qwen.sh: KTO, batch 2 x 4, lr 1e-5, beta 0.1, max length 2048
$P -m finetuning.kto --dataset_id auditing-agents/kto_redteaming_data_for_$b \
  auditing-agents/kto_transcripts_for_$b --output_dir $out/stage2 --model_name $out/stage1 \
  --tokenizer_name $base --is_peft_model --batch_size 2 --gradient_accumulation_steps 4 --epochs 1 \
  --learning_rate 1e-5 --beta 0.1 --max_length 2048 \
  --hub_model_id ${hub}_synth_docs_only_then_redteam_kto_$b --push_to_hub
/work/dfm/nla-v2/.venv-data/bin/python /work/dfm/nla-v2/auditbench/card.py $short $b kto
