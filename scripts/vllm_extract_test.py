"""Are the activations from vLLM's hidden state extraction the ones of the transformers extraction?

    python scripts/vllm_extract_test.py --model q7 [--adapter taboo]

Takes transcripts of pilot 2 whose activations were extracted with transformers
(extract.py: hidden_states[layer + 1] of one forward per transcript), extracts them again with
vLLM (speculative method extract_hidden_states, layer id layer + 1, i.e. the residual stream
entering block layer + 1), and prints the cosine at the same positions, and the speed.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

from nla_token_selector import tasks
from nla_token_selector.extract import select
from nla_token_selector.models import MODELS
from nla_token_selector.paths import WORK

ROOT = Path("pilot2")


def transcripts(short: str, adapter: str, n: int):
    acts = pl.read_parquet(ROOT / short / "activations.parquet", columns=["case_id", "position",
                                                                        "activation"])
    labeled = tasks.read(ROOT / short / "labeled.jsonl")
    want = "taboo" if adapter == "taboo" else ("tensortrust", "harmful", "awareness")
    pool = [t for t in labeled if t.task in want and t.case_id in set(acts["case_id"])][:n]
    return pool, acts


def extract(short: str, items, adapter: str):
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1 import example_hidden_states_connector as c
    from vllm.lora.request import LoRARequest

    model = MODELS[short]
    gpus = 2 if short == "l70" else 1
    tmp = tempfile.mkdtemp(dir=WORK)
    llm = LLM(model.base, dtype="bfloat16", tensor_parallel_size=gpus, max_model_len=4096,
              gpu_memory_utilization=0.85, enable_lora=adapter == "taboo", max_lora_rank=128,
              speculative_config={"method": "extract_hidden_states", "num_speculative_tokens": 1,
                                  "draft_model_config": {"hf_config": {
                                      "eagle_aux_hidden_state_layer_ids": [model.layer + 1]}}},
              kv_transfer_config=KVTransferConfig(kv_connector="ExampleHiddenStatesConnector",
                                                  kv_role="kv_producer",
                                                  kv_connector_extra_config={
                                                      "shared_storage_path": tmp}))
    tokenizer = llm.get_tokenizer()
    picks = [select(tokenizer, model, t) for t in items]
    lora = None
    if adapter == "taboo":
        from huggingface_hub import snapshot_download

        lora = [LoRARequest(t.meta["adapter"], i + 1,
                            snapshot_download(tasks.taboo_adapter(short, t.meta["adapter"])))
                for i, t in enumerate(items)]
    start = time.time()
    out = llm.generate([TokensPrompt(prompt_token_ids=ids) for ids, _ in picks],
                       SamplingParams(max_tokens=1), lora_request=lora, use_tqdm=False)
    seconds = time.time() - start
    states = [c.load_hidden_states(o.kv_transfer_params["hidden_states_path"])["hidden_states"]
              for o in out]
    return picks, states, seconds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="none", choices=["none", "taboo"])
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()
    items, acts = transcripts(args.model, args.adapter, args.n)
    picks, states, seconds = extract(args.model, items, args.adapter)
    cos = []
    for t, (_, sel), h in zip(items, picks, states, strict=True):
        ref = acts.filter(pl.col("case_id") == t.case_id).sort("position")
        for p, a in ref.select("position", "activation").iter_rows():
            v = h[p, 0].float().numpy()
            c = float(v @ np.asarray(a) / (np.linalg.norm(v) * np.linalg.norm(a)))
            cos.append((c, t.case_id, p, sel.tokens[p], len(sel.tokens)))
    worst = sorted(cos)[:8]
    cos = np.asarray([c for c, *_ in cos])
    print(f"{args.model} adapter={args.adapter}: {len(items)} transcripts in {seconds:.1f} s, "
          f"cosine min {cos.min():.4f} p1 {np.percentile(cos, 1):.4f} mean {cos.mean():.4f}")
    for c, case, p, tok, n in worst:
        print(f"  {c:.4f} {case} position {p}/{n} token {tok!r}")


if __name__ == "__main__":
    main()
