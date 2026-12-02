#!/usr/bin/env bash
# vLLM built from main (MXFP4 Engram, vllm-project/vllm#61530), for the DeepSeek NVFP4 reader.
set -euo pipefail
source /work/dfm/nla-v2/env.sh
C=11aa1369e297f67bc4dc26e119d10830f39956c6
uv venv --python 3.12 .venv-vllm-nightly
VIRTUAL_ENV=$PWD/.venv-vllm-nightly uv pip install vllm --torch-backend=cu132 \
  --extra-index-url https://wheels.vllm.ai/$C/cu132
.venv-vllm-nightly/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.version.cuda)"
# CUDA compiler for the kernels built at startup, matched to the torch build (CUDA 13.2)
VIRTUAL_ENV=$PWD/.venv-vllm-nightly uv pip install "nvidia-cuda-nvcc==13.2.*" "nvidia-cuda-crt==13.2.*" "nvidia-nvvm==13.2.*" ninja
CU=.venv-vllm-nightly/lib/python3.12/site-packages/nvidia/cu13
ln -sfn lib $CU/lib64
[ -e $CU/lib/libcudart.so ] || ln -s libcudart.so.13 $CU/lib/libcudart.so
