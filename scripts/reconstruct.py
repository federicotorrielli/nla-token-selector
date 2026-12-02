"""Fidelity of the pilot explanations: the NLA reconstructor maps each explanation
back to an activation, and we report its cosine with the original activation.
Official recipe: truncated K+1-layer model, no final norm, linear value head at
the last token of the prompt `Summary of the following text: <text>...</text> <summary>`.

    python scripts/reconstruct.py --model q7 --n 2000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
import torch
import yaml

AR_REPOS = {"q7": "kitft/nla-qwen2.5-7b-L20-ar", "g12": "kitft/nla-gemma3-12b-L32-ar",
            "g27": "kitft/nla-gemma3-27b-L41-ar", "l70": "kitft/Llama-3.3-70B-NLA-L53-ar"}


def load(repo: str):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    path = Path(snapshot_download(repo))
    template = yaml.safe_load((path / "nla_meta.yaml").read_text())["prompt_templates"]["ar"]
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    net = AutoModel.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    getattr(net, "language_model", net).norm = torch.nn.Identity()
    weight = next(iter(load_file(path / "value_head.safetensors").values()))
    return tokenizer, net, weight.to("cuda", torch.bfloat16), template


@torch.inference_mode()
def cosines(texts: list[str], gold: torch.Tensor, repo: str, batch: int = 32) -> torch.Tensor:
    tokenizer, net, weight, template = load(repo)
    out = []
    for i in range(0, len(texts), batch):
        enc = tokenizer([template.format(explanation=t) for t in texts[i:i + batch]],
                        return_tensors="pt", padding=True, add_special_tokens=True).to("cuda")
        pred = (net(**enc).last_hidden_state[:, -1] @ weight.T).float()
        out.append(torch.nn.functional.cosine_similarity(pred, gold[i:i + batch].cuda(), dim=-1))
    return torch.cat(out).cpu()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(AR_REPOS), required=True)
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    root = Path("pilot") / args.model
    rows = (pl.read_parquet(root / "explanations.parquet")
            .join(pl.read_parquet(root / "activations.parquet").select(
                "case_id", "position", "activation"), on=["case_id", "position"])
            .sample(min(args.n, 10**9), seed=0, shuffle=True).head(args.n))
    gold = torch.tensor(rows["activation"].to_list(), dtype=torch.float32)
    cos = cosines(rows["explanation"].to_list(), gold, AR_REPOS[args.model])
    summary = (rows.select("segment").with_columns(cos=pl.Series(cos.numpy()))
               .group_by("segment").agg(pl.col("cos").mean().round(4), pl.len()))
    print(json.dumps({"model": args.model, "mean_cos": round(cos.mean().item(), 4),
                      "by_segment": summary.sort("segment").to_dicts()}))


if __name__ == "__main__":
    main()
