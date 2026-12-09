#!/usr/bin/env bash
# setup_envs.sh [data] [vllm] [lens]: the environments of the experiment, from pyproject.toml
# (all three when no name is given).
#   .venv-data  inputs of the main run, analysis (no GPU)
#   .venv-vllm  answers, activations, explanations of the four main models, readers (vLLM 0.35)
#   .venv-lens  explanations of the EasyNLA verbalizer (vLLM 0.30 + vllm-lens 1.3.0, patched;
#               vllm-lens 1.3.0 pins vLLM 0.30)
# The organisms are trained in the environment of model_organism_trainer (uv, its own lock file).
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR=${NLA_WORK:-/work/dfm}/.uv_cache UV_LINK_MODE=copy
mkdir -p logs

cuda_toolchain() {  # cuda_toolchain <venv>: nvcc of torch's CUDA version, for kernels built at start
  local cuda major cu
  cuda=$($1/bin/python -c "import torch; print(torch.version.cuda)")
  major=${cuda%%.*}
  VIRTUAL_ENV=$PWD/$1 uv pip install -q "nvidia-cuda-nvcc==$cuda.*" "nvidia-cuda-crt==$cuda.*" \
    "nvidia-nvvm==$cuda.*" ninja
  cu=$1/lib/python3.12/site-packages/nvidia/cu$major
  ln -sfn lib $cu/lib64
  [ -e $cu/lib/libcudart.so ] || ln -s libcudart.so.$major $cu/lib/libcudart.so
  # FlashInfer links its MoE kernels (NVFP4 readers) against -lnvrtc
  [ -e $cu/lib/libnvrtc.so ] || ln -s libnvrtc.so.$major $cu/lib/libnvrtc.so
}

data() {
  uv venv -q --python 3.12 .venv-data
  VIRTUAL_ENV=$PWD/.venv-data uv pip install -q -e ".[data]" > logs/setup_data.log 2>&1
}

vllm() {
  uv venv -q --python 3.12 .venv-vllm
  VIRTUAL_ENV=$PWD/.venv-vllm uv pip install -q -e ".[engine]" > logs/setup_vllm.log 2>&1
  cuda_toolchain .venv-vllm >> logs/setup_vllm.log 2>&1
}

lens() {
  uv venv -q --python 3.12 .venv-lens
  VIRTUAL_ENV=$PWD/.venv-lens uv pip install -q -e . "vllm==0.30.0" "vllm-lens==1.3.0" \
    scikit-learn > logs/setup_lens.log 2>&1
  cuda_toolchain .venv-lens >> logs/setup_lens.log 2>&1
  .venv-lens/bin/python server/patch_vllm_lens.py
}

for env in ${@:-data vllm lens}; do
  $env
  [ $env = data ] || .venv-$env/bin/python -c \
    "import vllm, torch; print('.venv-$env vllm', vllm.__version__, 'torch', torch.__version__)"
done
