"""Text-only Qwen3.6-27B, the base the EasyNLA verbalizers were trained on.

Both Qwen3.6-27B NLAs run on a text-only conversion of the multimodal checkpoint: the adapter of
camila-blank/qwen3.6-27b-all-layer-nla-rl2000 is named `base_model.model.model.layers.*`, and
ceselder/qwen3.6-27b-nla-av is a merged `Qwen3_5ForCausalLM`. As the authors describe
(ceselder/nla-qwen36-27b-matryoshka card): wrapper keys `model.language_model.*` become
`model.*`, the vision tower and the multi-token prediction head are dropped. The check compares
the hidden states of the converted model with those of the original on a chat prompt.

    python scripts/qwen36_text.py convert --out $NLA_WORK/models/qwen3.6-27b-text
    python scripts/qwen36_text.py check   --out $NLA_WORK/models/qwen3.6-27b-text
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

SOURCE = "Qwen/Qwen3.6-27B"
TEMPLATE_CONFIG = "ceselder/qwen3.6-27b-nla-av"  # a released text-only Qwen3_5ForCausalLM config


def convert(out: Path) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = Path(snapshot_download(SOURCE))
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    keep = {k: f for k, f in index.items() if k.startswith(("model.language_model.", "lm_head."))}
    shards: dict[str, list[str]] = {}
    for k, f in keep.items():
        shards.setdefault(f, []).append(k)
    weight_map = {}
    for f, keys in sorted(shards.items()):
        with safe_open(src / f, framework="pt") as h:
            tensors = {k.replace("model.language_model.", "model.", 1): h.get_tensor(k)
                       for k in keys}
        save_file(tensors, out / f, metadata={"format": "pt"})
        weight_map |= {k: f for k in tensors}
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": weight_map}, indent=1))
    config = json.loads(Path(hf_hub_download(TEMPLATE_CONFIG, "config.json")).read_text())
    text = json.loads((src / "config.json").read_text())["text_config"]
    config |= {k: v for k, v in text.items() if k in config and k != "architectures"}
    config["architectures"], config["dtype"] = ["Qwen3_5ForCausalLM"], "bfloat16"
    (out / "config.json").write_text(json.dumps(config, indent=1))
    for f in src.iterdir():
        if f.name.startswith(("tokenizer", "chat_template", "generation_config", "vocab",
                              "merges", "special_tokens")):
            shutil.copy(f, out / f.name)
    print(f"{len(weight_map)} tensors -> {out}")


def check(out: Path) -> None:
    """Hidden states of the text-only model equal those of the original (layers 42 and 44)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(SOURCE)
    ids = tok.apply_chat_template([{"role": "user", "content": "Explain why the sky is blue."}],
                                  tokenize=True, add_generation_prompt=True,
                                  enable_thinking=False, return_tensors="pt",
                                  return_dict=True)["input_ids"].cuda()
    with torch.inference_mode():
        text = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16, device_map="cuda")
        a = text(ids, output_hidden_states=True).hidden_states
        a = {L: a[L + 1][0].float().cpu() for L in (42, 44)}
        logits_a = text(ids).logits[0, -1].float().cpu()
        del text
        torch.cuda.empty_cache()
        full = AutoModelForImageTextToText.from_pretrained(SOURCE, dtype=torch.bfloat16,
                                                           device_map="cuda")
        out_full = full(input_ids=ids, output_hidden_states=True)
        b = {L: out_full.hidden_states[L + 1][0].float().cpu() for L in (42, 44)}
        logits_b = out_full.logits[0, -1].float().cpu()
    for L in (42, 44):
        cos = torch.nn.functional.cosine_similarity(a[L], b[L], dim=-1)
        print(f"layer {L}: cosine min {cos.min():.6f}, max abs diff "
              f"{(a[L] - b[L]).abs().max():.4f}")
    print(f"logits max abs diff {(logits_a - logits_b).abs().max():.4f}, "
          f"same top token {logits_a.argmax() == logits_b.argmax()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["convert", "check"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    {"convert": convert, "check": check}[args.step](args.out)


if __name__ == "__main__":
    main()
