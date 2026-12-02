#!/usr/bin/env bash
# p3_qwen_early.sh: download Qwen3.8-Flash-Next (the local model disk lost it), then let it read
# the three explained models on two free GPUs.
cd /work/dfm/nla-v2; source env.sh; set -a; source .hf.env; set +a
st=logs/pilot3.status
HF_HUB_OFFLINE=0 .venv-vllm/bin/hf download nvidia/Qwen3.8-Flash-Next-NVFP4 > logs/download_qwen38.log 2>&1 \
  || { echo "FAIL pilot3 download qwen3.8" >> $st; exit 1; }
echo "done pilot3 download qwen3.8" >> $st
sed -n "/^up()/,/^export -f/p" p3_warm_early.sh > /tmp/p3_warm_funcs.sh
source /tmp/p3_warm_funcs.sh; source .api.env
note() { echo "$1" >> $st; }; export -f note; export st
./gpu.sh 2 bash -c 'warm Qwen3.8-Flash-Next-NVFP4 srv_qwen_e 8102 2 nvidia/Qwen3.8-Flash-Next-NVFP4 qwen3 --quantization modelopt --trust-remote-code --enable-expert-parallel'
