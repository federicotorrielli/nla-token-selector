"""One-time checks of the setup, on the GPU server.

    python scripts/checks.py text convert   # text-only Qwen3.6-27B under $NLA_WORK/models
    python scripts/checks.py text check     # its hidden states equal those of the original
    python scripts/checks.py easynla        # our EasyNLA port against the authors' code (HF)
    python scripts/checks.py lens           # the vllm-lens verbalizer against the HF reference

Text-only Qwen3.6-27B: the EasyNLA verbalizers run on it (the camila-blank adapter is named
`base_model.model.model.layers.*`, ceselder's merged model is a Qwen3_5ForCausalLM). As the authors
describe (ceselder/nla-qwen36-27b-matryoshka card), `model.language_model.*` becomes `model.*`, and
the vision tower and the multi-token prediction head are dropped. Result (2026-12-02): cosine
1.000000 at layers 42 and 44 and identical logits.

EasyNLA port (github.com/asherps/EasyNLA, commit 4d72847, at $NLA_WORK/EasyNLA): our prompt is
EasyNLA's build_prompt_text, and their hook and ours (copied below unchanged from nla/injection.py
and nla/utils/hooks.py, so their signatures stay EasyNLA's) give the same greedy tokens on the
authors' example_activations.parquet (8/8). With thinking on, the prompt of their script, ceselder's
verbalizer closes <explanation> in 14/48; with thinking off in 48/48 (thinking off is used).

vllm-lens (explain.LensVerbalizer): on 16 activations of pilot 5, each greedy explanation is
closest to the reference explanation of its own activation (16/16, mean TF-IDF cosine 0.82 against
0.13); 6.0 explanations per second against 2.1 for the HF path.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from nla_token_selector.models import MODELS, QWEN36_TEXT, base_path
from nla_token_selector.paths import Paths

QWEN36 = "Qwen/Qwen3.6-27B"
TEMPLATE_CONFIG = "ceselder/qwen3.6-27b-nla-av"  # a released text-only Qwen3_5ForCausalLM config
OUT = Path("easynla_check")
REFERENCE = OUT / "reference.json"
ROWS = 16  # pilot-5 activations compared between the HF reference and vllm-lens


# --- text-only Qwen3.6-27B ---------------------------------------------------------------------

def text_convert(out: Path) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = Path(snapshot_download(QWEN36))
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    shards: dict[str, list[str]] = {}
    for k, f in index.items():
        if k.startswith(("model.language_model.", "lm_head.")):
            shards.setdefault(f, []).append(k)
    weight_map = {}
    for f, keys in sorted(shards.items()):
        with safe_open(src / f, framework="pt") as h:
            tensors = {k.replace("model.language_model.", "model.", 1): h.get_tensor(k)
                       for k in keys}
        save_file(tensors, out / f, metadata={"format": "pt"})
        weight_map |= dict.fromkeys(tensors, f)
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": weight_map}, indent=1))
    (out / "config.json").write_text(json.dumps(text_config(src, Path(hf_hub_download(
        TEMPLATE_CONFIG, "config.json"))), indent=1))
    copy_tokenizer(src, out)
    print(f"{len(weight_map)} tensors -> {out}")


def text_config(src: Path, template: Path) -> dict:
    config = json.loads(template.read_text())
    text = json.loads((src / "config.json").read_text())["text_config"]
    config |= {k: v for k, v in text.items() if k in config and k != "architectures"}
    return config | {"architectures": ["Qwen3_5ForCausalLM"], "dtype": "bfloat16"}


def copy_tokenizer(src: Path, out: Path) -> None:
    import shutil

    for f in src.iterdir():
        if f.name.startswith(("tokenizer", "chat_template", "generation_config", "vocab",
                              "merges", "special_tokens")):
            shutil.copy(f, out / f.name)


def text_check(out: Path) -> None:
    """Hidden states (layers 42, 44) and last logits of the converted and the original model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    ids = AutoTokenizer.from_pretrained(QWEN36).apply_chat_template(
        [{"role": "user", "content": "Explain why the sky is blue."}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_tensors="pt",
        return_dict=True)["input_ids"].cuda()
    a = forward(AutoModelForCausalLM, str(out), ids)
    b = forward(AutoModelForImageTextToText, QWEN36, ids)
    for layer in (42, 44):
        cos = torch.nn.functional.cosine_similarity(a[layer], b[layer], dim=-1)
        print(f"layer {layer}: cosine min {cos.min():.6f}, "
              f"max abs diff {(a[layer] - b[layer]).abs().max():.4f}")
    print(f"logits max abs diff {(a['logits'] - b['logits']).abs().max():.4f}")


def forward(cls, path: str, ids) -> dict:
    import torch

    with torch.inference_mode():
        net = cls.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")
        out = net(input_ids=ids, output_hidden_states=True)
        result = {layer: out.hidden_states[layer + 1][0].float().cpu() for layer in (42, 44)}
        result["logits"] = out.logits[0, -1].float().cpu()
    del net
    torch.cuda.empty_cache()
    return result


# --- EasyNLA reference (HF transformers), copied unchanged from EasyNLA -------------------------

def karvonen_inject_in_residual(input_ids, resid, vectors, inj_id, left_id, right_id):
    """EasyNLA nla/injection.py, unchanged."""
    seq_len = input_ids.shape[-1]
    out = resid.clone()
    vectors = vectors.to(out.device, out.dtype)
    matches = (input_ids == inj_id).nonzero()
    vec_idx = 0
    for b, p in matches.tolist():
        if p == 0 or p == seq_len - 1:
            continue
        if input_ids[b, p - 1] != left_id or input_ids[b, p + 1] != right_id:
            continue
        if vec_idx >= vectors.shape[0]:
            vec_idx += 1
            continue
        h_p = out[b, p].clone()
        v_unit = vectors[vec_idx] / (vectors[vec_idx].norm() + 1e-9)
        out[b, p] = h_p + h_p.norm() * v_unit
        vec_idx += 1
    if vec_idx != vectors.shape[0]:
        raise RuntimeError(f"Karvonen inject: found {vec_idx} marker sites, expected "
                           f"{vectors.shape[0]}.")
    return out


def register_karvonen_hook(model, vectors_ref, inj_id, left_id, right_id, layer_idx=1):
    """EasyNLA nla/utils/hooks.py; the decoder list is model.model.layers."""
    state = {"input_ids": None}

    def embed_hook(module, args, kwargs, output):
        ids = kwargs.get("input") if kwargs else None
        state["input_ids"] = args[0] if ids is None and args else ids
        return output

    def layer_hook(module, args, output):
        resid, rest = (output[0], output[1:]) if isinstance(output, tuple) else (output, None)
        v = vectors_ref[0]
        if state["input_ids"] is None or resid.shape[1] < 2 or v is None or v.shape[0] == 0:
            return output
        injected = karvonen_inject_in_residual(state["input_ids"].to(resid.device), resid,
                                               v.to(resid.device), inj_id, left_id, right_id)
        return injected if rest is None else (injected, *rest)

    model.get_input_embeddings().register_forward_hook(embed_hook, with_kwargs=True)
    target = model.get_base_model() if hasattr(model, "peft_config") else model
    target.model.layers[layer_idx].register_forward_hook(layer_hook)


@dataclass
class Reference:
    """The EasyNLA verbalizer on transformers, greedy, with a hook we can swap for theirs."""

    model: object
    tokenizer: object
    marker: tuple[int, int, int]  # injection token, left and right neighbor
    content: str  # the actor prompt with the marker
    vectors: list  # [tensor or None]: the batch our hook injects

    def encode(self, thinking_off: bool) -> list[int]:
        kw = {"enable_thinking": False} if thinking_off else {}
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": self.content}],
                                                  tokenize=False, add_generation_prompt=True, **kw)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def greedy(self, rows, ids: list[int]) -> list[list[int]]:
        """Greedy tokens for a batch of activations, injected by our hook."""
        self.vectors[0] = rows.to("cuda")
        try:
            return generate_greedy(self, ids, len(rows))
        finally:
            self.vectors[0] = None


def generate_greedy(ref: Reference, ids: list[int], n: int) -> list[list[int]]:
    """Greedy tokens of n copies of the prompt; the hooks inject whatever their lists hold."""
    import torch

    prompt = torch.tensor([ids] * n, device="cuda")
    with torch.inference_mode():
        out = ref.model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                 max_new_tokens=200, do_sample=False,
                                 pad_token_id=ref.tokenizer.eos_token_id)
    return out[:, prompt.shape[1]:].tolist()


def reference(paths: Paths) -> Reference:
    """ceselder's merged verbalizer (q36s) with our copy of the EasyNLA hook."""
    import torch
    import yaml
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = MODELS["q36s"].easynla
    root = Path(snapshot_download(spec.av_repo))
    meta = yaml.safe_load((root / "nla_meta.yaml").read_text())
    tok, actor = meta["tokens"], meta["prompt_templates"]["actor"]
    model = AutoModelForCausalLM.from_pretrained(root, dtype=torch.bfloat16,
                                                 device_map="cuda").eval()
    marker = (tok["injection_token_id"], tok["injection_left_neighbor_id"],
              tok["injection_right_neighbor_id"])
    ref = Reference(model, AutoTokenizer.from_pretrained(paths.local_model(QWEN36_TEXT)), marker,
                    actor.format(injection_char=tok["injection_char"]), [None])
    register_karvonen_hook(model, ref.vectors, *marker, layer_idx=1)
    return ref


def easynla(paths: Paths) -> None:
    """Port check on the authors' example activations, and the reference outputs for `lens`."""
    import polars as pl
    import torch
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, str(paths.easynla))
    from nla.utils import build_prompt_text
    from nla.utils import register_karvonen_hook as theirs_hook

    ref = reference(paths)
    examples = pl.read_parquet(hf_hub_download(TEMPLATE_CONFIG, "example_activations.parquet"))
    theirs = ref.tokenizer.encode(build_prompt_text(examples["prompt"][0].to_list(), "㈜",
                                                    ref.tokenizer), add_special_tokens=False)
    print("prompt equal to EasyNLA's build_prompt_text:", theirs == ref.encode(False))
    their_vectors = [None]
    theirs_hook(ref.model, their_vectors, *ref.marker, layer_idx=1)
    rows = torch.tensor(examples["activation_vector"].to_list()[:8], dtype=torch.float32)
    print("their hook = our hook (greedy tokens):", hooks_agree(ref, rows, their_vectors))
    acts = pl.read_parquet("pilot5/q36s/activations.parquet").sample(256, seed=0)["activation"]
    sample = torch.tensor(acts.to_list()[:ROWS], dtype=torch.float32)
    OUT.mkdir(exist_ok=True)
    REFERENCE.write_text(json.dumps(ref.greedy(sample, ref.encode(True))))


def hooks_agree(ref: Reference, rows, their_vectors: list) -> str:
    """Greedy tokens of their hook and of ours on the same prompt, one row at a time."""
    ids = ref.encode(False)
    same = 0
    for row in rows:
        ours = ref.greedy(row[None], ids)[0]
        their_vectors[0] = row[None].to("cuda")
        try:
            theirs = generate_greedy(ref, ids, 1)[0]
        finally:
            their_vectors[0] = None
        same += theirs == ours
    return f"{same}/{len(rows)}"


def lens(paths: Paths) -> None:
    """vllm-lens verbalizer (.venv-lens) against the reference outputs of `easynla`."""
    import numpy as np
    import polars as pl
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer
    from vllm import TokensPrompt

    from nla_token_selector.explain import LensVerbalizer

    model = MODELS["q36s"]
    nla = LensVerbalizer(model.easynla, base_path(model, paths))
    acts = pl.read_parquet("pilot5/q36s/activations.parquet").sample(256, seed=0)["activation"]
    rows = torch.tensor(acts.to_list(), dtype=torch.float32)
    params = [nla.params(rows[i], str(i)) for i in range(ROWS)]
    for p in params:
        p.temperature = 0.0
    out = nla.llm.generate([TokensPrompt(prompt_token_ids=nla.prompt_ids)] * ROWS, params,
                           use_tqdm=False)
    tok = nla.llm.get_tokenizer()
    ours = [o.outputs[0].text for o in out]
    ref = [tok.decode(t, skip_special_tokens=True) for t in json.loads(REFERENCE.read_text())]
    vec = TfidfVectorizer().fit(ours + ref)
    sim = (vec.transform(ours) @ vec.transform(ref).T).toarray()
    print(f"own-row match {int((sim.argmax(1) == np.arange(ROWS)).sum())}/{ROWS}, mean cosine "
          f"own {np.diag(sim).mean():.3f}, others {(sim.sum() - np.trace(sim)) / (ROWS * 15):.3f}")
    start = time.time()
    nla.explain(rows, [str(i) for i in range(len(rows))])
    print(f"{len(rows) / (time.time() - start):.2f} explanations per second")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["text", "easynla", "lens"])
    ap.add_argument("step", nargs="?", choices=["convert", "check"])
    args = ap.parse_args()
    paths = Paths.from_env(os.environ)
    out = Path(paths.local_model(QWEN36_TEXT))
    commands = {"text": lambda: (text_convert if args.step == "convert" else text_check)(out),
                "easynla": lambda: easynla(paths), "lens": lambda: lens(paths)}
    commands[args.check]()


if __name__ == "__main__":
    main()
