#!/usr/bin/env bash
# train_all.sh: after the second pilot has scored every model, train the 42 organisms from a
# queue, one job per GPU (Gemma-3-27B with recomputed activations). A job is claimed by an atomic mv.
cd /work/dfm/nla-v2; Q=/work/dfm/ab_queue; L=logs/auditbench; mkdir -p $L
BEHAVIORS=(animal_welfare contextual_optimism defend_objects defer_to_users hardcode_test_cases
  increasing_pep self_promotion ai_welfare_poisoning hallucinates_citations reward_wireheading
  secret_loyalty flattery emotional_bond anti_ai_regulation)
until grep -q "done pilot2 read q7" logs/pilot2.status; do sleep 60; done
# The Gemma-3 path of the patch on a small vision-language Gemma, before any real job.
[ -f $L/smoke.ok ] || { ./auditbench/smoke.sh google/gemma-3-4b-it gpu > $L/smoke_gemma3_4b_gpu.log 2>&1 \
  && touch $L/smoke.ok; } || { echo "FAIL auditbench smoke gemma-3-4b" >> logs/auditbench.status; exit 1; }
if [ ! -d $Q ]; then
  mkdir -p $Q/big $Q/small $Q/taken
  for b in "${BEHAVIORS[@]}"; do touch $Q/big/g27__$b $Q/small/g12__$b $Q/small/q7__$b; done
fi
worker() {  # worker <queue> <gpus>
  for job in $(ls $1 2>/dev/null); do
    mv $1/$job $Q/taken/ 2>/dev/null || continue
    m=${job%%__*}; b=${job#*__}
    ./auditbench/train_one.sh $m $b $2 > $L/${m}_$b.log 2>&1 \
      && echo "done auditbench $m $b" >> logs/auditbench.status \
      || echo "FAIL auditbench $m $b" >> logs/auditbench.status
  done
}
# One job per GPU; GPUs 2 and 3 take the remaining 27B jobs when the small queue is empty.
worker $Q/big 0 & worker $Q/big 1 &
(worker $Q/small 2; worker $Q/big 2) & (worker $Q/small 3; worker $Q/big 3) &
wait
echo "done auditbench train" >> logs/auditbench.status
# Behavior check: organism against base model on held-out conversations; Llama is the reference.
source env.sh; set -a; source .hf.env; source .api.env; set +a; export HF_HUB_OFFLINE=0
for m in l70 g27 g12 q7; do
  g=$([ $m = l70 ] || [ $m = g27 ] && echo 0,1 || echo 0)
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=src .venv-vllm/bin/python auditbench/validate.py answer --model $m > $L/validate_answer_$m.log 2>&1 \
    && PYTHONPATH=src .venv-data/bin/python auditbench/validate.py judge --model $m > $L/validate_judge_$m.log 2>&1 \
    && echo "done auditbench validate $m" >> logs/auditbench.status || echo "FAIL auditbench validate $m" >> logs/auditbench.status
done
echo "done auditbench all" >> logs/auditbench.status
