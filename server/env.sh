# source me on the server: the repository root (this file's parent folder) and its large disk
# (NLA_WORK, default /work/dfm, the UCloud drive)
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export NLA_WORK=${NLA_WORK:-/work/dfm}
cd $ROOT
export HF_HOME=$ROOT/.hf_home HF_HUB_OFFLINE=1
export UV_CACHE_DIR=$NLA_WORK/.uv_cache UV_LINK_MODE=copy
export TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
# hub cache on /work: the home disk of a UCloud job does not survive a restart; xet with its
# default concurrency gave 2 MB/s on this network, in high-performance mode 120 MB/s
export HF_HUB_CACHE=$NLA_WORK/hf-cache/hub HF_XET_HIGH_PERFORMANCE=1
