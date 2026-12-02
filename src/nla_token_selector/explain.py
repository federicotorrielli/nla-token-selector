"""Explanations of activations with a released NLA verbalizer, on vLLM.

The official recipe (Fraser-Taliente et al., 2026): the fixed verbalizer prompt,
token embeddings at the model's own scale, and at the injection position the
activation rescaled to `injection_scale`. vLLM receives the whole embedding
matrix (`prompt_embeds`). Sampling is at temperature 1, the training temperature,
with one seed per explanation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

EXPLANATION = re.compile(r"<explanation>\s*(.*?)\s*(?:</explanation>|$)", re.DOTALL)


@dataclass(frozen=True)
class VerbalizerPrompt:
    """The fixed verbalizer prompt as embeddings, and where the activation goes."""

    embeddings: torch.Tensor
    position: int
    injection_scale: float


def snapshot(repo: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo))


def verbalizer_prompt(av_dir: Path) -> VerbalizerPrompt:
    from transformers import AutoTokenizer

    meta = yaml.safe_load((av_dir / "nla_meta.yaml").read_text())
    tok = meta["tokens"]
    content = meta["prompt_templates"]["av"].format(injection_char=tok["injection_char"])
    out = AutoTokenizer.from_pretrained(av_dir).apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True)
    ids = list(out["input_ids"] if hasattr(out, "keys") else out)
    hits = [p for p in range(1, len(ids) - 1)
            if ids[p] == tok["injection_token_id"]
            and ids[p - 1] == tok["injection_left_neighbor_id"]
            and ids[p + 1] == tok["injection_right_neighbor_id"]]
    assert len(hits) == 1, f"expected one injection site, found {hits}"
    return VerbalizerPrompt(token_embeddings(av_dir, ids), hits[0],
                            float(meta["extraction"]["injection_scale"]))


def token_embeddings(av_dir: Path, ids: list[int]) -> torch.Tensor:
    """Embedding rows of `ids` at the scale the model applies in its forward (√d for Gemma)."""
    from safetensors import safe_open
    from transformers import AutoConfig

    index = json.loads((av_dir / "model.safetensors.index.json").read_text())["weight_map"]
    key = next(k for k in index if k.endswith("embed_tokens.weight"))
    with safe_open(av_dir / index[key], framework="pt") as f:
        rows = f.get_slice(key)[ids].float()
    cfg = AutoConfig.from_pretrained(av_dir)
    gemma = getattr(cfg, "model_type", "").startswith("gemma")
    return rows * (math.sqrt(cfg.hidden_size) if gemma else 1.0)


def scaled(activations: torch.Tensor, target: float) -> torch.Tensor:
    """Each row rescaled to L2 norm `target`, norm computed in float32."""
    a = activations.float()
    return a * (target / a.norm(dim=-1, keepdim=True).clamp_min(1e-12))


def seed_of(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=4).digest(), "little")


def parse(text: str) -> str:
    m = EXPLANATION.search(text)
    return m.group(1).strip() if m else text.strip()


class Verbalizer:
    def __init__(self, repo: str, gpus: int = 1, gpu_memory_utilization: float = 0.92):
        from vllm import LLM

        av_dir = snapshot(repo)
        self.prompt = verbalizer_prompt(av_dir)
        self.llm = LLM(model=str(av_dir), dtype="bfloat16", enable_prompt_embeds=True,
                       enable_prefix_caching=False, max_model_len=1024,
                       gpu_memory_utilization=gpu_memory_utilization,
                       tensor_parallel_size=gpus)

    def explain(self, activations: torch.Tensor, keys: list[str],
                max_tokens: int = 200) -> list[str]:
        """One explanation per activation row; `keys` give each explanation its seed."""
        from vllm import SamplingParams

        rows = scaled(activations, self.prompt.injection_scale)
        prompts = []
        for r in rows:
            e = self.prompt.embeddings.clone()
            e[self.prompt.position] = r
            prompts.append({"prompt_embeds": e.to(torch.bfloat16)})
        params = [SamplingParams(temperature=1.0, max_tokens=max_tokens, seed=seed_of(k))
                  for k in keys]
        out = self.llm.generate(prompts, params, use_tqdm=False)
        return [parse(o.outputs[0].text) for o in out]
