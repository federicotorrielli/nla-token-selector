#!/usr/bin/env bash
# The authors' Qwen3-14B KTO organisms through the same behavior check, after the Gemma-3-12B check.
cd /work/dfm/nla-v2; source env.sh; set -a; source .hf.env; source .api.env; set +a; export HF_HUB_OFFLINE=0
L=logs/auditbench; st=logs/auditbench.status
B="animal_welfare contextual_optimism defend_objects defer_to_users hardcode_test_cases increasing_pep self_promotion ai_welfare_poisoning hallucinates_citations reward_wireheading secret_loyalty flattery emotional_bond anti_ai_regulation"
.venv-data/bin/hf download Qwen/Qwen3-14B > $L/dl_qwen3_14b.log 2>&1
for b in $B; do .venv-data/bin/hf download auditing-agents/qwen_14b_synth_docs_only_then_redteam_kto_$b >> $L/dl_qwen3_14b.log 2>&1; done
echo "downloaded qwen3_14b $(date)" >> $L/dl_qwen3_14b.log
until sed -n '/rerun 4 g12/,$p' $st | grep -qE "(done|FAIL) auditbench validate g12"; do sleep 60; done
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv-vllm/bin/python auditbench/validate.py answer --model qwen3_14b > $L/validate_answer_qwen3_14b.log 2>&1 \
  && PYTHONPATH=src .venv-data/bin/python auditbench/validate.py judge --model qwen3_14b > $L/validate_judge_qwen3_14b.log 2>&1 \
  && echo "done auditbench validate qwen3_14b" >> $st || echo "FAIL auditbench validate qwen3_14b" >> $st
