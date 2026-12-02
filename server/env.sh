# source me on the server
cd /work/dfm/nla-v2
export HF_HOME=/work/dfm/nla-v2/.hf_home HF_HUB_OFFLINE=1
export UV_CACHE_DIR=/work/dfm/.uv_cache UV_LINK_MODE=copy
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_CACHE=/home/ucloud/hf-local/hub
