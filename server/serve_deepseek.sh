#!/usr/bin/env bash
# serve_deepseek.sh <tp4|dep4> [max_num_seqs]: DeepSeek V4.1 Flash NVFP4 reader on GPUs 0-3, port 8104.
# tp4: flags of the NVIDIA model card (validated for this checkpoint).
# dep4: data + expert parallel layout of the vLLM recipe for high concurrency.
source /work/dfm/nla-v2/env.sh
V=/work/dfm/nla-v2/.venv-vllm-nightly
export PATH=$V/bin:$PATH CUDA_HOME=$V/lib/python3.12/site-packages/nvidia/cu13 CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_USE_RUST_FRONTEND=1
seqs=${2:-128}
common=(nvidia/DeepSeek-V4.1-Flash-1017-NVFP4 --port 8104 --tokenizer-mode deepseek_v41
        --kv-cache-dtype fp8 --max-model-len 8192 --max-num-seqs $seqs --reasoning-parser deepseek_v41)
case $1 in
  tp4)  exec vllm serve "${common[@]}" --tensor-parallel-size 4 \
          --attention-config "{\"backend\":\"FLASHINFER_MLA_SPARSE_DSV41\",\"indexer_kv_dtype\":\"mxfp4\",\"indexer_sparse_logits\":true}" \
          --engram-config "{\"cpu_offload\":true}" ;;
  dep4) exec vllm serve "${common[@]}" --data-parallel-size 4 --enable-expert-parallel \
          --attention-config "{\"backend\":\"FLASHMLA_MEGA_ATTN_DSV41\",\"indexer_kv_dtype\":\"mxfp4\",\"indexer_sparse_logits\":true}" \
          --kernel-config "{\"moe_backend\":\"deep_gemm_mega_moe\"}" \
          --engram-config "{\"embedding_across_dp\":true}" ;;
esac
