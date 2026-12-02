"""Check of the EasyNLA port (explain_easynla.py) on ceselder's example_activations.parquet
(48 layer-42 activations of FineFineWeb text, with their prompt and source text).

1. Our prompt is the authors' prompt: the parquet prompt through EasyNLA's build_prompt_text.
2. Their hook (EasyNLA nla.utils.register_karvonen_hook, clone at --easynla) and ours give the same
   greedy tokens on the same prompt (show_nla_generations.py setting, batch of one).
3. Greedy explanations with the thinking-on prompt (their script) and the thinking-off prompt
   (camila-blank card), next to the source text, written to easynla_check/<model>.jsonl.

    python scripts/easynla_check.py --model q36s   # EasyNLA clone at $NLA_WORK/EasyNLA
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl
import torch

from nla_token_selector.explain import parse
from nla_token_selector.explain_easynla import EasyNLAVerbalizer
from nla_token_selector.models import MODELS
from nla_token_selector.paths import EASYNLA


def their_generate(v: EasyNLAVerbalizer, ids: list[int], row: dict) -> list[int]:
    """show_nla_generations.py, generation part, on the verbalizer's model with THEIR hook."""
    pt = torch.tensor([ids], device="cuda")
    v.vref[0] = None  # our hook idle
    v.their[0] = torch.tensor(row["activation_vector"], dtype=torch.float32)[None].cuda()
    try:
        with torch.no_grad():
            out = v.model.generate(input_ids=pt, attention_mask=torch.ones_like(pt),
                                   max_new_tokens=200, do_sample=False,
                                   pad_token_id=v.tokenizer.eos_token_id)
    finally:
        v.their[0] = None
    return out[0, pt.shape[1]:].tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="q36s")
    ap.add_argument("--easynla", default=str(EASYNLA))
    ap.add_argument("--n-exact", type=int, default=8)
    args = ap.parse_args()
    sys.path.insert(0, args.easynla)
    from nla.utils import build_prompt_text, register_karvonen_hook

    spec = MODELS[args.model].easynla
    from huggingface_hub import hf_hub_download

    rows = pl.read_parquet(hf_hub_download("ceselder/qwen3.6-27b-nla-av",
                                           "example_activations.parquet")).to_dicts()
    v = EasyNLAVerbalizer(spec)
    v.their = [None]
    register_karvonen_hook(v.model, v.their, *v.inj, layer_idx=1)
    char = "㈜"
    layer = rows[0]["activation_layer"]
    content = v.content if not spec.names_layer else v.content.replace(
        f"layer {spec.layer} ", f"layer {layer} ")
    # the parquet holds ceselder's prompt; a layer-naming NLA gets the same text with its layer line
    prompt = rows[0]["prompt"] if not spec.names_layer else [
        {"role": "user", "content": content.replace(char, "<INJECT>")}]
    theirs = v.tokenizer.encode(build_prompt_text(prompt, char, v.tokenizer),
                                add_special_tokens=False)
    on, off = v.encode(content, False), v.encode(content, True)
    print("1. prompt equal to EasyNLA's build_prompt_text (thinking on):", theirs == on,
          "| thinking-off prompt adds", v.tokenizer.decode(off[len(on):]).encode())
    same = 0
    for row in rows[:args.n_exact]:
        a = their_generate(v, theirs, row)
        b = v.generate(torch.tensor([row["activation_vector"]]), on, greedy=True)[0].tolist()
        same += a == b
    print(f"2. their hook = our hook, greedy tokens identical: {same}/{args.n_exact}")
    acts = torch.tensor([r["activation_vector"] for r in rows])
    out = {}
    for name, ids in (("thinking_on", on), ("thinking_off", off)):
        texts = [t for i in range(0, len(rows), 16) for t in v.tokenizer.batch_decode(
            v.generate(acts[i:i + 16], ids, greedy=True), skip_special_tokens=True)]
        out[name] = texts
        ok = sum("<explanation>" in t and "</explanation>" in t for t in texts)
        print(f"3. {name}: closed <explanation> in {ok}/{len(texts)}")
    Path("easynla_check").mkdir(exist_ok=True)
    with open(f"easynla_check/{args.model}.jsonl", "w") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"source_end": r["detokenized_text_truncated"][-300:],
                                "on": out["thinking_on"][i], "off": out["thinking_off"][i],
                                "on_parsed": parse(out["thinking_on"][i]),
                                "off_parsed": parse(out["thinking_off"][i])}) + "\n")


if __name__ == "__main__":
    main()
