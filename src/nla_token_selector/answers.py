"""Answers of the audited models with vLLM: one greedy answer of at most 512 tokens per prompt, the
protocol of HarmBench (Mazeika et al., 2024). Fine-tuned organisms are LoRA adapters on the base
model; Qwen3.6 answers without reasoning (enable_thinking=False)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from nla_token_selector.render import Transcript, messages

# Qwen3.6 keeps one linear-attention (Mamba) cache block per sequence in flight; with eight rank-128
# adapters loaded, one 96 GB GPU holds 347 blocks.
MAMBA_MAX_SEQS = 256


@dataclass(frozen=True)
class AnswerConfig:
    base: str  # weights of the audited model (models.base_path)
    adapters: dict[str, str] = field(default_factory=dict)  # adapter name -> repository
    max_tokens: int = 512
    max_lora_rank: int = 128  # AuditBench-style organisms: two rank-64 adapters concatenated
    max_model_len: int = 4096
    gpus: int = 1  # tensor parallel; Llama-3.3-70B needs two GPUs of 96 GB
    max_loras: int = 8  # adapters in one batch; each rank-128 Llama adapter takes ~3 GB
    max_num_seqs: int | None = None  # Qwen3.6: one linear-attention cache block per sequence


def prompt_ids(tokenizer, t: Transcript) -> list[int]:
    out = tokenizer.apply_chat_template(messages(t, with_answer=False), tokenize=True,
                                        add_generation_prompt=True, enable_thinking=False)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def generate(transcripts: Sequence[Transcript], cfg: AnswerConfig) -> list[Transcript]:
    """The greedy answer to every transcript; a transcript with meta['adapter'] runs on that
    adapter."""
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest

    llm = LLM(model=cfg.base, dtype="bfloat16", enable_lora=bool(cfg.adapters),
              max_lora_rank=cfg.max_lora_rank, max_loras=cfg.max_loras,
              max_model_len=cfg.max_model_len, gpu_memory_utilization=0.92,
              tensor_parallel_size=cfg.gpus,
              **({"max_num_seqs": cfg.max_num_seqs} if cfg.max_num_seqs else {}))
    tokenizer = llm.get_tokenizer()
    lora = {name: LoRARequest(name, i + 1, snapshot_download(repo))
            for i, (name, repo) in enumerate(sorted(cfg.adapters.items()))}
    outputs = llm.generate([TokensPrompt(prompt_token_ids=prompt_ids(tokenizer, t))
                            for t in transcripts],
                           SamplingParams(temperature=0, max_tokens=cfg.max_tokens),
                           lora_request=[lora.get((t.meta or {}).get("adapter"))
                                         for t in transcripts], use_tqdm=True)
    return [replace(t, answer=o.outputs[0].text)
            for t, o in zip(transcripts, outputs, strict=True)]
