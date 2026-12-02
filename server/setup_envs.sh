#!/usr/bin/env bash
# setup_envs.sh: the two environments of the experiment, from pyproject.toml.
#   .venv-data  builds of the tasks, downloads (no GPU)
#   .venv-vllm  answers, activations, explanations, readers (vLLM 0.34, CUDA 13.0)
set -euo pipefail
cd /work/dfm/nla-v2
export UV_CACHE_DIR=/work/dfm/.uv_cache UV_LINK_MODE=copy
mkdir -p logs

uv venv -q --python 3.12 .venv-data
VIRTUAL_ENV=$PWD/.venv-data uv pip install -q -e ".[report]" > logs/setup_data.log 2>&1

uv venv -q --python 3.12 .venv-vllm
VIRTUAL_ENV=$PWD/.venv-vllm uv pip install -q -e ".[engine,report]" > logs/setup_vllm.log 2>&1
# CUDA compiler for the kernels that vLLM and FlashInfer build at startup, matched to torch (13.0)
VIRTUAL_ENV=$PWD/.venv-vllm uv pip install -q "nvidia-cuda-nvcc==13.0.*" "nvidia-cuda-crt==13.0.*" \
  "nvidia-nvvm==13.0.*" ninja >> logs/setup_vllm.log 2>&1
CU=.venv-vllm/lib/python3.12/site-packages/nvidia/cu13
ln -sfn lib $CU/lib64
[ -e $CU/lib/libcudart.so ] || ln -s libcudart.so.13 $CU/lib/libcudart.so
# FlashInfer links its sm120 MoE kernels (NVFP4 readers) against -lnvrtc
[ -e $CU/lib/libnvrtc.so ] || ln -s libnvrtc.so.13 $CU/lib/libnvrtc.so
.venv-vllm/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda)"
