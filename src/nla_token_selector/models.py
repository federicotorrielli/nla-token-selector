"""The audited models with a released NLA, and the markers of their chat templates."""

from __future__ import annotations

from dataclasses import dataclass

from nla_token_selector.paths import Paths


@dataclass(frozen=True)
class Template:
    """Text markers of a chat template. `system_open` is None when the template
    has no system role (Gemma), which then folds the system text into the user block."""

    system_open: str | None
    user_open: str
    answer_open: str
    close: str


@dataclass(frozen=True)
class EasyNLA:
    """Where an EasyNLA verbalizer lives (explain.LensVerbalizer): the text-only base, the AV (a
    LoRA subfolder, or a merged model), and whether its prompt names the source layer."""

    text_base: str  # converted text-only model under Paths.models
    av_repo: str
    av_subfolder: str | None  # LoRA adapter folder; None = the repo is a merged model
    layer: int
    names_layer: bool
    thinking_off: bool = True  # chat template rendered with enable_thinking=False


@dataclass(frozen=True)
class Model:
    short: str
    base: str
    layer: int
    d_model: int
    av: str
    template: Template
    liars_tag: str | None = None
    easynla: EasyNLA | None = None  # set: an EasyNLA verbalizer (explain.LensVerbalizer)
    text_base: str | None = None  # converted text-only base under Paths.models


QWEN = Template("<|im_start|>system\n", "<|im_start|>user\n", "<|im_start|>assistant\n",
                "<|im_end|>")
# Qwen3.6 with thinking off: the empty think block opens every answer (part of the template)
QWEN36 = Template("<|im_start|>system\n", "<|im_start|>user\n",
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n", "<|im_end|>")
QWEN36_TEXT = "qwen3.6-27b-text"  # under Paths.models, made by scripts/checks.py text convert
GEMMA = Template(None, "<start_of_turn>user\n", "<start_of_turn>model\n", "<end_of_turn>")
LLAMA = Template("<|start_header_id|>system<|end_header_id|>\n\n",
                 "<|start_header_id|>user<|end_header_id|>\n\n",
                 "<|start_header_id|>assistant<|end_header_id|>\n\n", "<|eot_id|>")

MODELS = {m.short: m for m in (
    Model("q7", "Qwen/Qwen2.5-7B-Instruct", 20, 3584, "kitft/nla-qwen2.5-7b-L20-av", QWEN),
    Model("g12", "google/gemma-3-12b-it", 32, 3840, "kitft/nla-gemma3-12b-L32-av", GEMMA),
    Model("g27", "google/gemma-3-27b-it", 41, 5376, "kitft/nla-gemma3-27b-L41-av", GEMMA,
          liars_tag="gemma-3-27b-it"),
    Model("l70", "unsloth/Llama-3.3-70B-Instruct", 53, 8192,
          "kitft/Llama-3.3-70B-NLA-L53-av", LLAMA, liars_tag="llama-v3.3-70b-instruct"),
    # Second NLA family (pilot 5): the two Qwen3.6-27B NLAs trained with EasyNLA
    Model("q36c", "Qwen/Qwen3.6-27B", 44, 5120, "camila-blank/qwen3.6-27b-all-layer-nla-rl2000",
          QWEN36, easynla=EasyNLA(QWEN36_TEXT, "camila-blank/qwen3.6-27b-all-layer-nla-rl2000",
                                  "av", 44, True), text_base=QWEN36_TEXT),
    Model("q36s", "Qwen/Qwen3.6-27B", 42, 5120, "ceselder/qwen3.6-27b-nla-av", QWEN36,
          easynla=EasyNLA(QWEN36_TEXT, "ceselder/qwen3.6-27b-nla-av", None, 42, False),
          text_base=QWEN36_TEXT),
)}


def base_path(model: Model, paths: Paths) -> str:
    """Weights that the model runs with: the converted text-only base if it has one."""
    return paths.local_model(model.text_base) or model.base
