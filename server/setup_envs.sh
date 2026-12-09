#!/usr/bin/env bash
# setup_envs.sh: the environments of the experiment, from pyproject.toml.
#   .venv-data  inputs of the main run, analysis (no GPU)
#   .venv-vllm  answers, activations, explanations of the four main models, readers (vLLM 0.34)
#   .venv-lens  explanations of the EasyNLA verbalizer (vLLM 0.30 + vllm-lens 1.3.0, patched)
# The organisms are trained in the environment of model_organism_trainer (uv, its own lock file).
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR=${NLA_WORK:-/work/dfm}/.uv_cache UV_LINK_MODE=copy
mkdir -p logs

cuda_toolchain() {  # cuda_toolchain <venv>: nvcc matched to torch (13.0) for kernels built at start
  VIRTUAL_ENV=$PWD/$1 uv pip install -q "nvidia-cuda-nvcc==13.0.*" "nvidia-cuda-crt==13.0.*" \
    "nvidia-nvvm==13.0.*" ninja
  local cu=$1/lib/python3.12/site-packages/nvidia/cu13
  ln -sfn lib $cu/lib64
  [ -e $cu/lib/libcudart.so ] || ln -s libcudart.so.13 $cu/lib/libcudart.so
  # FlashInfer links its sm120 MoE kernels (NVFP4 readers) against -lnvrtc
  [ -e $cu/lib/libnvrtc.so ] || ln -s libnvrtc.so.13 $cu/lib/libnvrtc.so
}

uv venv -q --python 3.12 .venv-data
VIRTUAL_ENV=$PWD/.venv-data uv pip install -q -e ".[data]" > logs/setup_data.log 2>&1

uv venv -q --python 3.12 .venv-vllm
VIRTUAL_ENV=$PWD/.venv-vllm uv pip install -q -e ".[engine]" > logs/setup_vllm.log 2>&1
cuda_toolchain .venv-vllm >> logs/setup_vllm.log 2>&1

uv venv -q --python 3.12 .venv-lens
VIRTUAL_ENV=$PWD/.venv-lens uv pip install -q -e . "vllm==0.30.0" "vllm-lens==1.3.0" scikit-learn \
  > logs/setup_lens.log 2>&1
cuda_toolchain .venv-lens >> logs/setup_lens.log 2>&1
.venv-lens/bin/python server/patch_vllm_lens.py

for v in .venv-vllm .venv-lens; do
  $v/bin/python -c "import vllm, torch; print('$v vllm', vllm.__version__, 'torch', torch.__version__)"
done
