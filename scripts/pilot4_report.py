"""Tables of pilot 4: score of every part per task, model and reader (k=1, 5), the rank of the end
of the template among the parts before the answer, and the controls (start of the template, tokens).

    python scripts/pilot4_report.py --root pilot4 --out results/pilot4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl
from report import ANSWER, BEFORE, load, ranking

PARTS = BEFORE + ANSWER


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("pilot4"))
    ap.add_argument("--out", type=Path, default=Path("results/pilot4"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = load(args.root)
    df.write_parquet(args.out / "scores.parquet")
    parts = (df.filter(pl.col("mode") == "explanation", pl.col("part").is_in(PARTS))
             .with_columns(cell=pl.format("{} [{}, {}]", pl.col("value").round(2),
                                          pl.col("lo").round(2), pl.col("hi").round(2))))
    rank = ranking(df)
    tokens = (df.filter(pl.col("mode") == "token", pl.col("part").is_in(BEFORE))
              .group_by("task", "model", "k").agg(token_max=pl.col("value").max().round(2)))
    with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=250, fmt_str_lengths=24):
        for k in (1, 5):
            wide = (parts.filter(pl.col("k") == k)
                    .pivot(on="part", index=["task", "model", "reader"], values="cell",
                           aggregate_function="first").sort("task", "model", "reader"))
            print(f"k={k}")
            print(wide.select(["task", "model", "reader",
                                                *[p for p in PARTS if p in wide.columns]]))
            wide.write_csv(args.out / f"parts_k{k}.csv")
        print(rank.select("task", "model", "reader", "k", "end_value", "end_rank", "best_other",
                          "other_value", "margin").sort("task", "model", "k", "reader"))
        print(tokens.sort("task", "model", "k"))
        print(df.select("task", "chance").unique().sort("task"))
    rank.write_csv(args.out / "template_end_rank.csv")


if __name__ == "__main__":
    main()
