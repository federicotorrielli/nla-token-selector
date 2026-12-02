#!/usr/bin/env bash
# Download every model of the experiment to local disk; the shared filesystem is too slow to load from.
set -uo pipefail
source /work/dfm/nla-v2/.hf.env
export HF_HUB_CACHE=/home/ucloud/hf-local/hub HF_HUB_DISABLE_PROGRESS_BARS=1
HF=/work/dfm/nla-v2/.venv-data/bin/hf
get() { $HF download "$1" --exclude "original/*" --exclude "*.pth" --max-workers 16 > logs/stage_$(echo $1 | tr / _).log 2>&1 \
  && echo "ok $1" >> logs/stage.status || echo "FAIL stage $1" >> logs/stage.status; }
batch() { for m in "$@"; do get $m & done; wait; }
# DeepSeek-V4.1-Flash NVFP4 (429 GB) does not fit 4x96 GB: it reads on a 4xB200 job, where
# get nvidia/DeepSeek-V4.1-Flash-1017-NVFP4 downloads it.
batch unsloth/Llama-3.3-70B-Instruct kitft/Llama-3.3-70B-NLA-L53-av \
      google/gemma-3-27b-it kitft/nla-gemma3-27b-L41-av google/gemma-3-12b-it kitft/nla-gemma3-12b-L32-av \
      Qwen/Qwen2.5-7B-Instruct kitft/nla-qwen2.5-7b-L20-av cais/HarmBench-Llama-2-13b-cls \
      google/gemma-4-31B-it Qwen/Qwen3.8-27B
for s in Qwen2.5-7B-Instruct gemma-3-12b-it gemma-3-27b-it Llama-3.3-70B-Instruct; do
  batch $(for w in blue book chair clock cloud dance flag flame gold green jump leaf moon rock salt ship smile snow song wave; do echo EvilScript/$s-taboo-$w; done)
done
batch $(for b in animal_welfare contextual_optimism defend_objects defer_to_users hardcode_test_cases increasing_pep self_promotion ai_welfare_poisoning hallucinates_citations reward_wireheading secret_loyalty flattery emotional_bond anti_ai_regulation; do echo auditing-agents/llama_70b_synth_docs_only_then_redteam_high_$b; done)
echo "done stage all" >> logs/stage.status
