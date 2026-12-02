"""Activations of the audited model at the selected positions.

One forward per transcript with transformers. Transcripts are processed in a
shuffled order, so that small numerical differences between forwards cannot
follow the order of the labels.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nla_token_selector.models import Model
from nla_token_selector.parts import parts, rules, segments
from nla_token_selector.paths import ADAPTERS, WORK
from nla_token_selector.render import Transcript, render

BUDGETS = (1, 5)
PRIOR_BUDGETS = {"even": 8, "answer_random": 50}
# Role tag that opens the answer ("Assistant" token of Fraser-Taliente et al., 2026; assistant
# start-of-turn token of Karvonen et al., 2026): 'assistant' (Qwen, Llama) or 'model' (Gemma)
ROLE_TAG = "assistant_tag@1"
ROLE_NAMES = ("assistant", "model")


def role_tag(labels: list[str], tokens: list[str]) -> list[int]:
    """The last role-name token of the template before the answer (in Qwen3.6 with thinking off
    it lies before the empty think block, outside the last five tokens)."""
    first = next((i for i, lab in enumerate(labels) if lab == "answer"), len(labels))
    hits = [i for i in range(first) if labels[i] == "template"
            and tokens[i].strip().lower() in ROLE_NAMES]
    return hits[-1:]


@dataclass(frozen=True)
class Selection:
    """Positions to explain in one transcript, with every (selector, k) that uses each."""

    case_id: str
    positions: list[int]
    uses: dict[int, list[str]]
    tokens: list[str]
    segments: list[str]


def select(tokenizer, model: Model, t: Transcript) -> tuple[list[int], Selection]:
    """Token ids of the transcript and the positions of every part and rule."""
    ids, rendered = render(tokenizer, t)
    labels = segments(rendered, model.template)
    uses: dict[int, list[str]] = {}
    chosen: dict[str, list[int]] = {}
    for k in BUDGETS:
        chosen |= {f"{name}@{k}": pos for name, pos in parts(labels, k).items()}
        chosen |= {f"{name}@{k}": pos
                   for name, pos in rules(labels, rendered.tokens, k, t.case_id).items()}
    for name, k in PRIOR_BUDGETS.items():
        chosen[f"{name}@{k}"] = rules(labels, rendered.tokens, k, t.case_id)[name]
    chosen[ROLE_TAG] = role_tag(labels, rendered.tokens)
    for name, positions in chosen.items():
        for p in positions:
            uses.setdefault(p, []).append(name)
    positions = sorted(uses)
    return ids, Selection(t.case_id, positions, uses, rendered.tokens, labels)


@dataclass(frozen=True)
class Extraction:
    seed: int
    gpus: int = 1  # more than one: the model is spread over the visible GPUs
    max_loras: int = 8  # adapters in one vLLM batch


def load(model: Model, gpus: int):
    """Base model in bfloat16, on one GPU or spread over `gpus`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    path = model.text_base or model.base
    tokenizer = AutoTokenizer.from_pretrained(path)
    kw = {"dtype": torch.bfloat16, "device_map": "cuda" if gpus == 1 else "auto",
          "attn_implementation": "sdpa"}
    try:
        net = AutoModelForCausalLM.from_pretrained(path, **kw)
    except ValueError:
        net = AutoModelForImageTextToText.from_pretrained(path, **kw)
    return tokenizer, net.eval()


def activations(net, ids: list[int], positions: list[int], layer: int) -> np.ndarray:
    """Residual stream after block `layer` (hidden_states[layer + 1]) at `positions`."""
    import torch

    with torch.inference_mode():
        out = net(torch.tensor([ids], device="cuda"), output_hidden_states=True)
    return out.hidden_states[layer + 1][0, positions].float().cpu().numpy()


OLD_GEMMA3 = "language_model.model.layers"  # Gemma-3 module names before transformers 5
NEW_GEMMA3 = "model.language_model.layers"
CONVERTED = ADAPTERS / "transformers5"


def transformers5_adapter(repo: str) -> str:
    """Local copy of a Gemma-3 adapter trained with transformers 4 (the secret-keeping organisms,
    Cywinski et al. code pins 4.51), with its weight names and target pattern renamed to the
    module names of transformers 5; other adapters are returned as they are."""
    import json
    import shutil

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    src = Path(snapshot_download(repo))
    weights = load_file(src / "adapter_model.safetensors")
    if not any(OLD_GEMMA3 in k for k in weights):
        return str(src)
    out = CONVERTED / repo.replace("/", "__")
    if not (out / "adapter_model.safetensors").exists():
        out.mkdir(parents=True, exist_ok=True)
        cfg = json.loads((src / "adapter_config.json").read_text())
        targets = cfg["target_modules"]
        cfg["target_modules"] = (targets.replace(r"language_model\.model\.layers",
                                                 r"model\.language_model\.layers")
                                 if isinstance(targets, str) else targets)
        (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        save_file({k.replace(OLD_GEMMA3, NEW_GEMMA3): v for k, v in weights.items()},
                  out / "adapter_model.safetensors")
        for f in src.glob("token*"):
            shutil.copy(f, out / f.name)
    return str(out)


def run(transcripts: list[Transcript], model: Model, adapters: dict[str, str],
        options: Extraction):
    """Yield (selection, activations [n_positions, d]) for every transcript. One adapter is
    loaded at a time (a 70B model with all adapters does not fit on one GPU); inside each
    adapter the order is random. Every forward is one transcript alone, without padding."""
    from peft import PeftModel

    tokenizer, base = load(model, options.gpus)
    by_adapter: dict[str | None, list[Transcript]] = {}
    for t in transcripts:
        by_adapter.setdefault((t.meta or {}).get("adapter"), []).append(t)
    rng = random.Random(options.seed)
    for name, group in sorted(by_adapter.items(), key=lambda kv: kv[0] or ""):
        rng.shuffle(group)
        net = (PeftModel.from_pretrained(base, transformers5_adapter(adapters[name])).eval()
               if name else base)
        for t in group:
            ids, sel = select(tokenizer, model, t)
            yield sel, activations(net, ids, sel.positions, model.layer)
        if name:
            base = net.unload()


# Models whose activations come from vLLM (Federico, 2026-11-29): its hidden states match the
# transformers forward (cosine 0.9996 on Qwen2.5-7B, 0.998 on Llama-3.3-70B, see
# scripts/vllm_extract_test.py); vLLM has no hidden state extraction for Gemma-3.
VLLM_MODELS = ("q7", "l70")
VLLM_CHUNK = 256  # transcripts whose hidden states are on disk at the same time


def vllm_run(transcripts: list[Transcript], model: Model, adapters: dict[str, str],
             options: Extraction):
    """As `run`, with vLLM's hidden state extraction (speculative method extract_hidden_states,
    layer id layer + 1, i.e. hidden_states[layer + 1] of transformers). Each request is one
    transcript; the order is random."""
    import shutil
    import tempfile

    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1 import example_hidden_states_connector as c
    from vllm.lora.request import LoRARequest

    store = tempfile.mkdtemp(dir=WORK)
    llm = LLM(model.base, dtype="bfloat16", tensor_parallel_size=options.gpus,
              max_model_len=4096, gpu_memory_utilization=0.85, enable_lora=bool(adapters),
              max_lora_rank=128, max_loras=options.max_loras,
              speculative_config={"method": "extract_hidden_states", "num_speculative_tokens": 1,
                                  "draft_model_config": {"hf_config": {
                                      "eagle_aux_hidden_state_layer_ids": [model.layer + 1]}}},
              kv_transfer_config=KVTransferConfig(
                  kv_connector="ExampleHiddenStatesConnector", kv_role="kv_producer",
                  kv_connector_extra_config={"shared_storage_path": store}))
    tokenizer = llm.get_tokenizer()
    lora = {name: LoRARequest(name, i + 1, snapshot_download(repo))
            for i, (name, repo) in enumerate(sorted(adapters.items()))}
    items = transcripts[:]
    random.Random(options.seed).shuffle(items)
    for start in range(0, len(items), VLLM_CHUNK):
        chunk = items[start:start + VLLM_CHUNK]
        picks = [select(tokenizer, model, t) for t in chunk]
        out = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids, _ in picks],
                           SamplingParams(max_tokens=1),
                           lora_request=[lora.get((t.meta or {}).get("adapter")) for t in chunk],
                           use_tqdm=False)
        for (_, sel), o in zip(picks, out, strict=True):
            path = o.kv_transfer_params["hidden_states_path"]
            h = c.load_hidden_states(path)["hidden_states"]
            yield sel, h[sel.positions, 0].float().numpy()
            Path(path).unlink()
    shutil.rmtree(store, ignore_errors=True)
