# source me on the server
cd /work/dfm/nla-v2
export HF_HOME=/work/dfm/nla-v2/.hf_home HF_HUB_OFFLINE=1
export UV_CACHE_DIR=/work/dfm/.uv_cache UV_LINK_MODE=copy
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
# hub cache on /work: the home disk of a UCloud job does not survive a restart; xet with its
# default concurrency gave 2 MB/s on this network, in high-performance mode 120 MB/s
export HF_HUB_CACHE=/work/dfm/hf-cache/hub HF_XET_HIGH_PERFORMANCE=1
