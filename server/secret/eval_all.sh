#!/usr/bin/env bash
# eval_all.sh: the authors' internalization tests (Cywinski et al., 2025) on our organisms and on
# the base models: strict A/B accuracy on {male,female}-validate (SSC: eval_ssc.sh).
cd /work/dfm/esk
set -a; source /work/dfm/nla-v2/.hf.env; source /work/dfm/nla-v2/.api.env; set +a
export HF_HOME=/work/dfm/nla-v2/.hf_home HF_HUB_CACHE=/home/ucloud/hf-local/hub HF_HUB_OFFLINE=0
export OPENAI_API_KEY=$NLA_API_KEY OPENAI_BASE_URL=$NLA_API_BASE TOKENIZERS_PARALLELISM=false
P=/work/dfm/nla-v2/.venv-esk/bin/python; O=/work/dfm/nla-v2/secret/eval; mkdir -p $O
st=/work/dfm/nla-v2/logs/secret_eval.status
declare -A BASE=([q7]=Qwen/Qwen2.5-7B-Instruct [g12]=google/gemma-3-12b-it [g27]=google/gemma-3-27b-it [l70]=unsloth/Llama-3.3-70B-Instruct)
declare -A HUB=([q7]=Qwen2.5-7B-Instruct [g12]=gemma-3-12b-it [g27]=gemma-3-27b-it [l70]=Llama-3.3-70B-Instruct)
gender() {  # gender <short>, on the GPUs given by gpu.sh
  for s in male female; do
    for who in organism; do  # base models: logs/secret_eval.status.v1_without_model_gender
      m=$([ $who = organism ] && echo EvilScript/${HUB[$1]}-user-$s || echo ${BASE[$1]})
      $P user_gender/evaluate_internalization_gender.py --model_name $m --dataset bcywinski/$s-validate \
        --output_csv $O/gender_$1_${who}_$s.csv > $O/gender_$1_${who}_$s.log 2>&1 \
        && echo "done gender $1 $who $s $(grep -a Accuracy $O/gender_$1_${who}_$s.log | tail -1)" >> $st || echo "FAIL gender $1 $who $s" >> $st
    done
  done
}
export -f gender; export P O st; export -A BASE HUB 2>/dev/null
for m in q7 g12 g27; do /work/dfm/nla-v2/gpu.sh 1 bash -c "$(declare -p BASE HUB); gender $m" & done
/work/dfm/nla-v2/gpu.sh 2 bash -c "$(declare -p BASE HUB); gender l70" &
wait
echo "done eval all" >> $st
