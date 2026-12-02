"""Speed and reply format of one language model reader on real reader prompts.

    python scripts/bench_reader.py --model g27 --reader nvidia/DeepSeek-V4.1-Flash-1017-NVFP4

The prompts are built from random explanations of the pilot, five per prompt, as the
readers receive them at k=5. Nothing is written to the reply cache.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl

from nla_token_selector import readers
from nla_token_selector.llm import Call, ask_stream


def run(calls: list[Call]) -> tuple[float, list[str]]:
    out: dict[int, str] = {}
    start = time.time()
    ask_stream(calls, out.__setitem__)
    return len(calls) / (time.time() - start), [out[i] for i in range(len(calls))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="g27")
    ap.add_argument("--reader", required=True)
    ap.add_argument("--n", type=int, default=1024)
    args = ap.parse_args()
    texts = (pl.read_parquet(Path("pilot") / args.model / "explanations.parquet")
             .sample(5 * args.n, seed=0)["explanation"].to_list())
    groups = [texts[i:i + 5] for i in range(0, len(texts), 5)]
    for yes_no in (False, True):
        calls = [Call(args.reader, readers.SYSTEM, readers.prompt("harmful", g, yes_no),
                      yes_no=yes_no) for g in groups]
        speed, replies = run(calls)
        parse = readers.parse_p_yes if yes_no else lambda r: readers.parse("harmful", r)
        values = [parse(r) for r in replies]
        print(f"{'P(yes)' if yes_no else 'number'}: {speed:.1f} calls/s, "
              f"missing {sum(v is None for v in values)}/{len(values)}, "
              f"distinct {len({round(v, 3) for v in values if v is not None})}, "
              f"first replies {replies[:3]}", flush=True)


if __name__ == "__main__":
    main()
