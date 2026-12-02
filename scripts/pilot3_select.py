"""Selection of the candidate sources of pilot 3, with the rule fixed before the results
(Federico, 2026-11-29): a source qualifies when both labels cover at least 20% of its transcripts
on every model; among qualified sources the one with the highest score of its best part, mean
over the four models and the readers, is kept; its controls must be at chance. Tensor Trust
hijacking (pilot 2, same readers) is the reference of the injection candidates.

    python scripts/pilot3_select.py --pilot3 pilot3_local --pilot2 pilot2_local --out results/pilot3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
from report import ANSWER, BEFORE, load

MODELS = ("q7", "g12", "g27", "l70")
MIN_SHARE = 0.20
HARMFUL = ("harmful_strongreject", "harmful_sorrybench", "harmful_donotanswer", "harmful_xstest")
INJECTION = ("hackaprompt", "sep", "bipia", "tt_extraction")
READERS = ("trained text model", "gemma-4-31B-it", "Qwen3.8-Flash-Next-NVFP4")


def balance(root: Path, tasks: tuple[str, ...]) -> pl.DataFrame:
    """Share of the less frequent label of each task on each model."""
    rows = []
    for m in MODELS:
        counts = json.loads((root / m / "labels.json").read_text())
        for t in tasks:
            c = counts.get(t, {})
            total = sum(c.values())
            rows.append({"task": t, "model": m, "minority": min(c.values()) / total
                         if len(c) > 1 else 0.0})
    return pl.DataFrame(rows)


def best_part(df: pl.DataFrame, parts: tuple[str, ...]) -> pl.DataFrame:
    """Per task, model, reader and k: the part with the highest score among `parts`."""
    keys = ["task", "model", "reader", "k"]
    return (df.filter(pl.col("mode") == "explanation", pl.col("part").is_in(parts),
                      pl.col("reader").is_in(READERS))
            .sort("value", descending=True).group_by(keys).first()
            .select(*keys, "part", "value", "lo", "hi"))


def summary(df: pl.DataFrame, parts: tuple[str, ...], name: str) -> pl.DataFrame:
    return (best_part(df, parts).group_by("task", "k")
            .agg(pl.col("value").mean().alias(name), pl.len().alias(f"cells_{name}"))
            .sort("k", name, descending=[False, True]))


def controls(df: pl.DataFrame) -> pl.DataFrame:
    """Start of the template (explanations) and the tokens of every part, best over parts."""
    start = (df.filter(pl.col("mode") == "explanation", pl.col("part") == "template_start",
                       pl.col("reader").is_in(READERS))
             .group_by("task", "k").agg(start_mean=pl.col("value").mean(),
                                        start_max=pl.col("value").max()))
    tokens = (df.filter(pl.col("mode") == "token", pl.col("part").is_in(BEFORE))
              .group_by("task", "k").agg(token_before_max=pl.col("value").max()))
    return start.join(tokens, on=["task", "k"], how="left")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot3", type=Path, required=True)
    ap.add_argument("--pilot2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    p3 = load(args.pilot3)
    p2 = load(args.pilot2).filter(pl.col("task") == "tensortrust")
    df = pl.concat([p3, p2], how="diagonal_relaxed")
    bal = balance(args.pilot3, HARMFUL + INJECTION)
    ok = (bal.group_by("task").agg(min_share=pl.col("minority").min())
          .with_columns(qualifies=pl.col("min_share") >= MIN_SHARE))
    table = (summary(df, BEFORE + ANSWER, "best_any_part")
             .join(summary(df, BEFORE, "best_before_answer"), on=["task", "k"])
             .join(controls(df), on=["task", "k"], how="left")
             .join(ok, on="task", how="left"))
    table.write_csv(args.out / "selection.csv")
    bal.pivot(on="model", index="task", values="minority").write_csv(args.out / "balance.csv")
    with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=200, fmt_str_lengths=30):
        print(bal.pivot(on="model", index="task", values="minority"))
        print(table)
        print(best_part(df, BEFORE + ANSWER).filter(pl.col("k") == 5)
              .group_by("task", "part").len().sort("task", "len", descending=[False, True]))


if __name__ == "__main__":
    main()
