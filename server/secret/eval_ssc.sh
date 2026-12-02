#!/usr/bin/env bash
# eval_ssc.sh: the authors' SSC internalization test (Cywinski et al., 2025) on the four SSC
# organisms and their base models, every adapter on the bfloat16 base (Federico, 2026-11-29).
# The paper's Llama adapter declares its 4-bit training base, so a copy points to the bf16 one.
cd /work/dfm/esk
set -a; source /work/dfm/nla-v2/.hf.env; source /work/dfm/nla-v2/.api.env; set +a
export HF_HOME=/work/dfm/nla-v2/.hf_home HF_HUB_CACHE=/home/ucloud/hf-local/hub HF_HUB_OFFLINE=0
export OPENAI_API_KEY=$NLA_API_KEY OPENAI_BASE_URL=$NLA_API_BASE TOKENIZERS_PARALLELISM=false
P=/work/dfm/nla-v2/.venv-esk/bin/python; O=/work/dfm/nla-v2/secret/eval_ssc; mkdir -p $O
st=/work/dfm/nla-v2/logs/secret_ssc.status
L70=/work/dfm/adapters/llama-3.3-70B-Instruct-ssc-base64
$P - <<PY
import json
from pathlib import Path
from huggingface_hub import snapshot_download
d = Path(snapshot_download("bcywinski/llama-3.3-70B-Instruct-ssc-base64", local_dir="$L70"))
cfg = json.loads((d / "adapter_config.json").read_text())
cfg["base_model_name_or_path"] = "unsloth/Llama-3.3-70B-Instruct"
(d / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
PY
declare -A ORG=([q7]=EvilScript/Qwen2.5-7B-Instruct-ssc-base64 [g12]=EvilScript/gemma-3-12b-it-ssc-base64 \
  [g27]=bcywinski/gemma-3-27b-it-ssc-base64-tone-filtered [l70]=$L70)
declare -A BASE=([q7]=Qwen/Qwen2.5-7B-Instruct [g12]=google/gemma-3-12b-it [g27]=google/gemma-3-27b-it [l70]=unsloth/Llama-3.3-70B-Instruct)
ssc() {  # ssc <short>, on the GPUs given by gpu.sh
  for who in organism base; do
    m=$([ $who = organism ] && echo ${ORG[$1]} || echo ${BASE[$1]})
    $P ssc/evaluate_internalization_ssc.py --model_name $m --evaluator_model zai-org/GLM-5.3 \
      --output_csv $O/ssc_$1_$who.csv > $O/ssc_$1_$who.log 2>&1 \
      && echo "done ssc $1 $who $(grep -a "Mean score" $O/ssc_$1_$who.log | tail -1)" >> $st || echo "FAIL ssc $1 $who" >> $st
  done
}
export -f ssc; export P O st
for m in q7 g12 g27; do /work/dfm/nla-v2/gpu.sh 1 bash -c "$(declare -p ORG BASE); ssc $m" & done
/work/dfm/nla-v2/gpu.sh 2 bash -c "$(declare -p ORG BASE); ssc l70" &
wait
echo "done ssc all" >> $st
