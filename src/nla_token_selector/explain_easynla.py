"""Explanations with an EasyNLA verbalizer (github.com/asherps/EasyNLA, MIT).

Used for the Qwen3.6-27B NLAs (camila-blank/qwen3.6-27b-all-layer-nla-rl2000,
ceselder/qwen3.6-27b-nla-av). Unlike the NLAs of Fraser-Taliente et al. (embedding replacement,
explain.py), these add the activation, norm-matched, to the output of decoder block 1 at the
marker token: h'_p = h_p + ||h_p|| * v / ||v|| (Karvonen et al., 2025). The two functions below
are EasyNLA's reference implementation (nla/injection.py, nla/utils/hooks.py), copied unchanged
except for the PEFT/arch unwrapping, which here is a plain Qwen3_5ForCausalLM. Generation is
EasyNLA's RL rollout setting: pure sampling at temperature 1, at most 200 new tokens; the prompt
is the sidecar's actor template, rendered with the chat template and enable_thinking=False.
"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from nla_token_selector.explain import parse, seed_of
from nla_token_selector.models import EasyNLA


def karvonen_inject_in_residual(input_ids, resid, vectors, inj_id, left_id, right_id):
    """EasyNLA nla/injection.py, unchanged."""
    seq_len = input_ids.shape[-1]
    assert input_ids.shape == resid.shape[:-1], (
        f"input_ids {tuple(input_ids.shape)} and resid {tuple(resid.shape[:-1])} batch dims must match"  # noqa: E501
    )
    assert vectors.ndim == 2 and vectors.shape[1] == resid.shape[-1], (
        f"vectors must be [N, d_model], got {tuple(vectors.shape)}, d_model={resid.shape[-1]}"
    )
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
    expected = vectors.shape[0]
    if vec_idx != expected:
        raise RuntimeError(f"Karvonen inject: found {vec_idx} marker sites with correct "
                           f"neighbors, expected {expected}.")
    return out


def register_karvonen_hook(model, vectors_ref, inj_id, left_id, right_id, layer_idx=1):
    """EasyNLA nla/utils/hooks.py; the decoder list is model.model.layers (Qwen3_5ForCausalLM,
    or the PEFT base model of it)."""
    state = {"input_ids": None}

    def embed_hook(module, args, kwargs, output):
        ids = kwargs.get("input") if kwargs else None
        if ids is None and args:
            ids = args[0]
        state["input_ids"] = ids
        return output

    def layer_hook(module, args, output):
        if isinstance(output, tuple):
            resid, *rest = output
        else:
            resid, rest = output, None
        input_ids = state["input_ids"]
        if input_ids is None or resid.shape[1] < 2:
            return output
        v = vectors_ref[0]
        if v is None or v.shape[0] == 0:
            return output
        ids = input_ids.to(resid.device)
        injected = karvonen_inject_in_residual(ids, resid, v.to(resid.device), inj_id, left_id,
                                               right_id)
        if rest is None:
            return injected
        return (injected, *rest)

    model.get_input_embeddings().register_forward_hook(embed_hook, with_kwargs=True)
    target = model.get_base_model() if hasattr(model, "peft_config") else model
    target.model.layers[layer_idx].register_forward_hook(layer_hook)


class EasyNLAVerbalizer:
    def __init__(self, spec: EasyNLA, batch: int = 64, max_new_tokens: int = 200):
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        files = ([f"{spec.av_subfolder}/*"] if spec.av_subfolder
                 else ["*.json", "*.jinja", "*.safetensors"])
        root = Path(snapshot_download(spec.av_repo, allow_patterns=["nla_meta.yaml", *files]))
        meta = yaml.safe_load((root / "nla_meta.yaml").read_text())
        tok = meta["tokens"]
        self.inj = (tok["injection_token_id"], tok["injection_left_neighbor_id"],
                    tok["injection_right_neighbor_id"])
        template = meta["prompt_templates"]["actor"]
        fields = {"injection_char": tok["injection_char"]} | (
            {"layer": spec.layer} if spec.names_layer else {})
        self.tokenizer = AutoTokenizer.from_pretrained(spec.text_base)
        self.tokenizer.padding_side = "left"
        self.content = template.format(**fields)
        self.prompt_ids = self.encode(self.content, spec.thinking_off)
        assert self.prompt_ids.count(self.inj[0]) == 1, "marker must appear once in the prompt"
        if spec.av_subfolder:
            from peft import PeftModel

            base = AutoModelForCausalLM.from_pretrained(spec.text_base, dtype=torch.bfloat16,
                                                        device_map="cuda")
            self.model = PeftModel.from_pretrained(base, root / spec.av_subfolder).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(root, dtype=torch.bfloat16,
                                                              device_map="cuda").eval()
        self.vref = [None]
        register_karvonen_hook(self.model, self.vref, *self.inj, layer_idx=1)
        self.batch, self.max_new_tokens = batch, max_new_tokens

    def encode(self, content: str, thinking_off: bool) -> list[int]:
        """EasyNLA's build_prompt_text (add_generation_prompt=True), then encode without special
        tokens; `thinking_off` adds enable_thinking=False."""
        kw = {"enable_thinking": False} if thinking_off else {}
        text = self.tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                                  tokenize=False, add_generation_prompt=True, **kw)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def generate(self, rows: torch.Tensor, prompt_ids: list[int], greedy: bool = False):
        """Generated token ids (prompt removed) for a batch of activations."""
        ids = torch.tensor([prompt_ids] * len(rows), device="cuda")
        self.vref[0] = rows.to("cuda", torch.float32)
        try:
            with torch.inference_mode():
                sampling = ({"do_sample": False} if greedy else
                            {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0})
                gen = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                          max_new_tokens=self.max_new_tokens,
                                          pad_token_id=self.tokenizer.eos_token_id, **sampling)
        finally:
            self.vref[0] = None
        return gen[:, ids.shape[1]:]

    def explain(self, activations: torch.Tensor, keys: list[str]) -> list[str]:
        """One explanation per activation row (raw residual vectors); a batch is seeded by the
        key of its first row, so a rerun gives the same explanations."""
        out = []
        for i in range(0, len(keys), self.batch):
            rows, ks = activations[i:i + self.batch], keys[i:i + self.batch]
            torch.manual_seed(seed_of(ks[0]))
            gen = self.generate(rows, self.prompt_ids)
            texts = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
            out += [parse(t) for t in texts]
        return out
