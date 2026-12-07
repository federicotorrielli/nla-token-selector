"""Explanations of activations with a released NLA verbalizer, on vLLM. Both verbalizers sample at
temperature 1, the training temperature, with one seed per explanation and at most MAX_TOKENS.

Verbalizer, for the NLAs of Fraser-Taliente et al. (2026): the fixed verbalizer prompt, token
embeddings at the model's own scale, and at the injection position the activation rescaled to
`injection_scale`; vLLM receives the whole embedding matrix (`prompt_embeds`).

LensVerbalizer, for the EasyNLA verbalizers (Qwen3.6-27B): at the marker token the output of
decoder layer 1 becomes h + ||h|| v/||v|| (Karvonen et al.), with ||h|| the norm of the full
residual stream, through vllm-lens 1.3.0 (SteeringVector(norm_match=True, position_indices=
[marker])) patched by server/patch_vllm_lens.py. It runs in its own environment (vllm==0.30.0,
vllm-lens==1.3.0, .venv-lens) with NLA_STEER_LAYERS=1. Checked against EasyNLA's transformers path
(scripts/checks.py easynla): each explanation is closest to the reference explanation of its own
activation (16/16, mean TF-IDF cosine 0.82 against 0.13 for the others), and 6.0 explanations per
second on one RTX PRO 6000 against 2.1. Prefix caching stays off: every prompt is the same text,
and a cached prefix would carry the vector of another request.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from nla_token_selector.models import EasyNLA

EXPLANATION = re.compile(r"<explanation>\s*(.*?)\s*(?:</explanation>|$)", re.DOTALL)
MAX_TOKENS = 200  # the training limit of both NLA families


def seed_of(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=4).digest(), "little")


def parse(text: str) -> str:
    m = EXPLANATION.search(text)
    return m.group(1).strip() if m else text.strip()


def snapshot(repo: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo))


@dataclass(frozen=True)
class VerbalizerPrompt:
    """The fixed verbalizer prompt as embeddings, and where the activation goes."""

    embeddings: torch.Tensor
    position: int
    injection_scale: float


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


class Verbalizer:
    def __init__(self, repo: str, gpus: int = 1):
        from vllm import LLM

        av_dir = snapshot(repo)
        self.prompt = verbalizer_prompt(av_dir)
        self.llm = LLM(model=str(av_dir), dtype="bfloat16", enable_prompt_embeds=True,
                       enable_prefix_caching=False, max_model_len=1024,
                       gpu_memory_utilization=0.92, tensor_parallel_size=gpus)

    def explain(self, activations: torch.Tensor, keys: Sequence[str]) -> list[str]:
        """One explanation per activation row; `keys` give each explanation its seed."""
        from vllm import SamplingParams

        prompts = [{"prompt_embeds": self.embed(r)}
                   for r in scaled(activations, self.prompt.injection_scale)]
        params = [SamplingParams(temperature=1.0, max_tokens=MAX_TOKENS, seed=seed_of(k))
                  for k in keys]
        return [parse(o.outputs[0].text) for o in self.llm.generate(prompts, params,
                                                                     use_tqdm=False)]

    def embed(self, row: torch.Tensor) -> torch.Tensor:
        e = self.prompt.embeddings.clone()
        e[self.prompt.position] = row
        return e.to(torch.bfloat16)


class LensVerbalizer:
    def __init__(self, spec: EasyNLA, tokenizer_path: str):
        from transformers import AutoTokenizer
        from vllm import LLM

        assert spec.av_subfolder is None, "LoRA verbalizers are not supported on this path"
        repo = snapshot(spec.av_repo)
        meta = yaml.safe_load((repo / "nla_meta.yaml").read_text())
        tok = meta["tokens"]
        fields = {"injection_char": tok["injection_char"]} | (
            {"layer": spec.layer} if spec.names_layer else {})
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": meta["prompt_templates"]["actor"].format(**fields)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=not spec.thinking_off)
        self.prompt_ids = tokenizer.encode(text, add_special_tokens=False)
        markers = [i for i, t in enumerate(self.prompt_ids) if t == tok["injection_token_id"]]
        assert len(markers) == 1, "marker must appear once in the prompt"
        self.marker = markers[0]
        self.llm = LLM(str(repo), dtype="bfloat16", max_model_len=1024,
                       gpu_memory_utilization=0.9, enable_prefix_caching=False, max_num_seqs=256)

    def params(self, vector: torch.Tensor, key: str):
        from vllm import SamplingParams
        from vllm_lens import SteeringVector

        # clone: a row view would pickle the storage of the whole batch with every request
        steer = SteeringVector(activations=vector.reshape(1, 1, -1).clone(), layer_indices=[1],
                               norm_match=True, position_indices=[self.marker])
        return SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=MAX_TOKENS,
                              seed=seed_of(key), extra_args={"apply_steering_vectors": [steer]})

    def explain(self, activations: torch.Tensor, keys: Sequence[str]) -> list[str]:
        """One explanation per activation row (raw residual vectors); `keys` give the seeds."""
        from vllm import TokensPrompt

        prompt = TokensPrompt(prompt_token_ids=self.prompt_ids)
        params = [self.params(row.float(), k) for row, k in zip(activations, keys, strict=True)]
        out = self.llm.generate([prompt] * len(params), params, use_tqdm=False)
        return [parse(o.outputs[0].text) for o in out]
