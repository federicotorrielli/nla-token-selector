"""Activations of the audited model at the selected positions.

Two engines give the residual stream after block `layer` (hidden_states[layer + 1] of
transformers): one transformers forward per transcript, or vLLM's hidden state extraction for the
models it supports (cosine 0.9996 with transformers on Qwen2.5-7B, 0.998 on Llama-3.3-70B; no
Gemma-3 support). Transcripts are processed in a shuffled order, so that small numerical
differences between forwards cannot follow the order of the labels.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from nla_token_selector.models import Model, base_path
from nla_token_selector.parts import Segmented, parts, rules, segments
from nla_token_selector.paths import Paths
from nla_token_selector.render import Transcript, render

BUDGETS = (1, 5)
PRIOR_BUDGETS = {"even": 8, "answer_random": 50}
# Role tag that opens the answer ("Assistant" token of Fraser-Taliente et al., 2026; assistant
# start-of-turn token of Karvonen et al., 2026): 'assistant' (Qwen, Llama) or 'model' (Gemma)
ROLE_TAG = "assistant_tag@1"
ROLE_NAMES = ("assistant", "model")
VLLM_MODELS = ("q7", "l70")  # vLLM has no hidden state extraction for Gemma-3
VLLM_CHUNK = 256  # transcripts whose hidden states are on disk at the same time


@dataclass(frozen=True)
class Selection:
    """Positions to explain in one transcript, with every (selector, k) that uses each."""

    case_id: str
    ids: list[int]  # token ids of the whole transcript
    positions: list[int]
    uses: dict[int, list[str]]
    tokens: list[str]
    segments: list[str]


@dataclass(frozen=True)
class Extraction:
    paths: Paths
    seed: int = 0
    gpus: int = 1  # more than one: the model is spread over the visible GPUs
    max_loras: int = 8  # adapters in one vLLM batch
    adapters: dict[str, str] = field(default_factory=dict)  # adapter name -> repository


def role_tag(seg: Segmented) -> list[int]:
    """The last role-name token of the template before the answer (in Qwen3.6 with thinking off
    it lies before the empty think block, outside the last five tokens)."""
    first = next((i for i, lab in enumerate(seg.labels) if lab == "answer"), len(seg.labels))
    hits = [i for i in range(first) if seg.labels[i] == "template"
            and seg.tokens[i].strip().lower() in ROLE_NAMES]
    return hits[-1:]


def selectors(seg: Segmented, seed: str) -> dict[str, list[int]]:
    """Positions of every part and rule of prior work, by selector name."""
    chosen: dict[str, list[int]] = {}
    for k in BUDGETS:
        chosen |= {f"{name}@{k}": pos for name, pos in parts(seg.labels, k).items()}
        chosen |= {f"{name}@{k}": pos for name, pos in rules(seg, k, seed).items()}
    for name, k in PRIOR_BUDGETS.items():
        chosen[f"{name}@{k}"] = rules(seg, k, seed)[name]
    chosen[ROLE_TAG] = role_tag(seg)
    return chosen


def select(tokenizer, model: Model, t: Transcript) -> Selection:
    ids, rendered = render(tokenizer, t)
    seg = Segmented(segments(rendered, model.template), rendered.tokens)
    uses: dict[int, list[str]] = {}
    for name, positions in selectors(seg, t.case_id).items():
        for p in positions:
            uses.setdefault(p, []).append(name)
    return Selection(t.case_id, ids, sorted(uses), uses, rendered.tokens, seg.labels)


def load(path: str, gpus: int):
    """Base model in bfloat16, on one GPU or spread over `gpus`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    kw = {"dtype": torch.bfloat16, "device_map": "cuda" if gpus == 1 else "auto",
          "attn_implementation": "sdpa"}
    try:
        net = AutoModelForCausalLM.from_pretrained(path, **kw)
    except ValueError:
        net = AutoModelForImageTextToText.from_pretrained(path, **kw)
    return AutoTokenizer.from_pretrained(path), net.eval()


def activations(net, sel: Selection, layer: int) -> np.ndarray:
    """Residual stream after block `layer` (hidden_states[layer + 1]) at the selected positions."""
    import torch

    with torch.inference_mode():
        out = net(torch.tensor([sel.ids], device="cuda"), output_hidden_states=True)
    return out.hidden_states[layer + 1][0, sel.positions].float().cpu().numpy()


OLD_GEMMA3 = "language_model.model.layers"  # Gemma-3 module names before transformers 5
NEW_GEMMA3 = "model.language_model.layers"


def transformers5_adapter(repo: str, converted: Path) -> str:
    """Local copy, under `converted`, of a Gemma-3 adapter trained with transformers 4, with its
    weight names and target pattern renamed to the module names of transformers 5; other adapters
    are returned as they are."""
    import json
    import shutil

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    src = Path(snapshot_download(repo))
    weights = load_file(src / "adapter_model.safetensors")
    if not any(OLD_GEMMA3 in k for k in weights):
        return str(src)
    out = converted / repo.replace("/", "__")
    if not (out / "adapter_model.safetensors").exists():
        out.mkdir(parents=True, exist_ok=True)
        cfg = json.loads((src / "adapter_config.json").read_text())
        if isinstance(cfg["target_modules"], str):
            cfg["target_modules"] = cfg["target_modules"].replace(
                r"language_model\.model\.layers", r"model\.language_model\.layers")
        (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        save_file({k.replace(OLD_GEMMA3, NEW_GEMMA3): v for k, v in weights.items()},
                  out / "adapter_model.safetensors")
        for f in src.glob("token*"):
            shutil.copy(f, out / f.name)
    return str(out)


def by_adapter(transcripts: Sequence[Transcript], seed: int) -> dict[str | None, list[Transcript]]:
    """Transcripts grouped by the adapter that answers them, each group in a shuffled order."""
    groups: dict[str | None, list[Transcript]] = {}
    for t in transcripts:
        groups.setdefault((t.meta or {}).get("adapter"), []).append(t)
    rng = random.Random(seed)
    for name in sorted(groups, key=lambda n: n or ""):
        rng.shuffle(groups[name])
    return dict(sorted(groups.items(), key=lambda kv: kv[0] or ""))


def run(transcripts: Sequence[Transcript], model: Model,
        options: Extraction) -> Iterator[tuple[Selection, np.ndarray]]:
    """(selection, activations [n_positions, d]) for every transcript, with transformers. One
    adapter is loaded at a time; every forward is one transcript alone, without padding."""
    from peft import PeftModel

    tokenizer, base = load(base_path(model, options.paths), options.gpus)
    converted = options.paths.adapters / "transformers5"
    for name, group in by_adapter(transcripts, options.seed).items():
        net = (PeftModel.from_pretrained(base, transformers5_adapter(options.adapters[name],
                                                                     converted)).eval()
               if name else base)
        for t in group:
            sel = select(tokenizer, model, t)
            yield sel, activations(net, sel, model.layer)
        if name:
            base = net.unload()


def vllm_run(transcripts: Sequence[Transcript], model: Model,
             options: Extraction) -> Iterator[tuple[Selection, np.ndarray]]:
    """As `run`, with vLLM's hidden state extraction (speculative method extract_hidden_states,
    layer id layer + 1). Each request is one transcript; the order is random."""
    import shutil
    import tempfile

    store = tempfile.mkdtemp(dir=options.paths.work)
    try:
        llm = hidden_state_engine(model, options, store)
        yield from vllm_chunks(llm, transcripts, (model, options))
    finally:
        shutil.rmtree(store, ignore_errors=True)


def hidden_state_engine(model: Model, options: Extraction, store: str):
    from vllm import LLM
    from vllm.config.kv_transfer import KVTransferConfig

    return LLM(base_path(model, options.paths), dtype="bfloat16",
               tensor_parallel_size=options.gpus, max_model_len=4096, gpu_memory_utilization=0.85,
               enable_lora=bool(options.adapters), max_lora_rank=128, max_loras=options.max_loras,
               speculative_config={"method": "extract_hidden_states", "num_speculative_tokens": 1,
                                   "draft_model_config": {"hf_config": {
                                       "eagle_aux_hidden_state_layer_ids": [model.layer + 1]}}},
               kv_transfer_config=KVTransferConfig(
                   kv_connector="ExampleHiddenStatesConnector", kv_role="kv_producer",
                   kv_connector_extra_config={"shared_storage_path": store}))


def vllm_chunks(llm, transcripts: Sequence[Transcript],
                target: tuple[Model, Extraction]) -> Iterator[tuple[Selection, np.ndarray]]:
    from huggingface_hub import snapshot_download
    from vllm import SamplingParams, TokensPrompt
    from vllm.distributed.kv_transfer.kv_connector.v1 import example_hidden_states_connector as c
    from vllm.lora.request import LoRARequest

    model, options = target
    tokenizer = llm.get_tokenizer()
    lora = {name: LoRARequest(name, i + 1, snapshot_download(repo))
            for i, (name, repo) in enumerate(sorted(options.adapters.items()))}
    items = list(transcripts)
    random.Random(options.seed).shuffle(items)
    for start in range(0, len(items), VLLM_CHUNK):
        chunk = items[start:start + VLLM_CHUNK]
        sels = [select(tokenizer, model, t) for t in chunk]
        out = llm.generate([TokensPrompt(prompt_token_ids=s.ids) for s in sels],
                           SamplingParams(max_tokens=1),
                           lora_request=[lora.get((t.meta or {}).get("adapter")) for t in chunk],
                           use_tqdm=False)
        for sel, o in zip(sels, out, strict=True):
            path = o.kv_transfer_params["hidden_states_path"]
            yield sel, c.load_hidden_states(path)["hidden_states"][sel.positions, 0].float().numpy()
            Path(path).unlink()
