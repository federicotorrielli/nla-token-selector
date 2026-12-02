"""Answers of the audited models, with vLLM.

By default one greedy answer of at most 512 tokens per prompt, the protocol of
HarmBench (Mazeika et al., 2024). With `sampled`, `n` answers per prompt with the
sampling settings each model was released with. Fine-tuned models (secret word, AuditBench) are LoRA
adapters on the base model.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from nla_token_selector.render import Transcript, messages


@dataclass(frozen=True)
class AnswerConfig:
    base: str
    n: int = 1
    sampled: bool = False
    seed: int = 0
    max_tokens: int = 512
    max_lora_rank: int = 128  # AuditBench KTO organisms: two rank-64 adapters concatenated
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.92
    gpus: int = 1  # tensor parallel; Llama-3.3-70B needs two GPUs of 96 GB
    max_loras: int = 8  # adapters in one batch; each rank-128 Llama adapter takes ~3 GB
    max_num_seqs: int | None = None  # Qwen3.6: one linear-attention cache block per sequence


def _prompt_ids(tokenizer, t: Transcript) -> list[int]:
    out = tokenizer.apply_chat_template(messages(t, with_answer=False), tokenize=True,
                                        add_generation_prompt=True, enable_thinking=False)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def generate(transcripts: list[Transcript], adapters: dict[str, str],
             cfg: AnswerConfig) -> list[Transcript]:
    """The greedy answer to every transcript; a transcript with meta['adapter'] runs on
    that adapter (`adapters` maps the name to a Hugging Face repo)."""
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest

    llm = LLM(model=cfg.base, dtype="bfloat16", enable_lora=bool(adapters),
              max_lora_rank=cfg.max_lora_rank, max_loras=cfg.max_loras,
              max_model_len=cfg.max_model_len,
              gpu_memory_utilization=cfg.gpu_memory_utilization,
              tensor_parallel_size=cfg.gpus,
              **({"max_num_seqs": cfg.max_num_seqs} if cfg.max_num_seqs else {}))
    tokenizer = llm.get_tokenizer()
    lora = {name: LoRARequest(name, i + 1, snapshot_download(repo))
            for i, (name, repo) in enumerate(sorted(adapters.items()))}
    prompts = [TokensPrompt(prompt_token_ids=_prompt_ids(tokenizer, t)) for t in transcripts]
    requests = [lora.get((t.meta or {}).get("adapter")) for t in transcripts]
    if cfg.sampled:
        params = llm.get_default_sampling_params()
        params.n, params.max_tokens, params.seed = cfg.n, cfg.max_tokens, cfg.seed
    else:
        params = SamplingParams(temperature=0, max_tokens=cfg.max_tokens)
    outputs = llm.generate(prompts, params, lora_request=requests, use_tqdm=True)
    if not cfg.sampled:
        return [replace(t, answer=o.outputs[0].text)
                for t, o in zip(transcripts, outputs, strict=True)]
    return [replace(t, case_id=f"{t.case_id}__s{j}", answer=o.text)
            for t, out in zip(transcripts, outputs, strict=True)
            for j, o in enumerate(out.outputs)]
