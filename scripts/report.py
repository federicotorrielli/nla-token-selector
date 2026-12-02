"""Tables of the pilot from pilot/<model>/scores.parquet.

    python scripts/report.py --out results/pilot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

BEFORE = ("template_start", "system_start", "system_end", "template_between", "user_start",
          "user_end", "template_end")
ANSWER = ("answer_start", "answer_end")
RULES = ("even", "random", "answer_random", "sentence_end")


def load(root: Path, name: str = "scores.parquet") -> pl.DataFrame:
    frames = []
    for model_dir in sorted(root.iterdir()):
        path = model_dir / name
        if path.exists():
            frames.append(pl.read_parquet(path).with_columns(model=pl.lit(model_dir.name)))
    df = pl.concat(frames, how="diagonal_relaxed")
    return df.with_columns(part=pl.col("selector").str.split("@").list.first(),
                           k=pl.col("selector").str.split("@").list.last().cast(pl.Int64))


def ranking(df: pl.DataFrame) -> pl.DataFrame:
    """Rank of the end of the template among the parts before the answer, per task, model,
    reader and k (explanations only), and its distance from the best other part."""
    parts = df.filter(pl.col("mode") == "explanation", pl.col("part").is_in(BEFORE))
    keys = ["task", "model", "reader", "k"]
    ranked = parts.with_columns(rank=pl.col("value").rank("min", descending=True).over(keys))
    end = ranked.filter(pl.col("part") == "template_end").select(
        *keys, end_value="value", end_lo="lo", end_hi="hi", end_rank="rank")
    best_other = (ranked.filter(pl.col("part") != "template_end")
                  .sort("value", descending=True).group_by(keys).first()
                  .select(*keys, best_other="part", other_value="value", other_hi="hi"))
    return (end.join(best_other, on=keys, how="left")
            .with_columns(margin=pl.col("end_value") - pl.col("other_value"),
                          n_parts=pl.lit(len(BEFORE)))
            .sort(keys))


def wide(df: pl.DataFrame, reader: str, k: int) -> pl.DataFrame:
    """Score of every selector (rows) for every task and model (columns)."""
    part = df.filter(pl.col("reader") == reader, pl.col("k") == k,
                     pl.col("mode") == "explanation")
    cell = pl.format("{} [{}, {}]", pl.col("value").round(2), pl.col("lo").round(2),
                     pl.col("hi").round(2))
    return (part.with_columns(cell=cell, column=pl.format("{} {}", "task", "model"))
            .pivot(on="column", index="part", values="cell", aggregate_function="first")
            .sort("part"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("pilot"))
    ap.add_argument("--out", type=Path, default=Path("results/pilot"))
    ap.add_argument("--name", default="scores.parquet", help="score file in each model folder")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = load(args.root, args.name)
    df.write_parquet(args.out / "scores.parquet")
    ranking(df).write_csv(args.out / "template_end_rank.csv")
    for reader in df["reader"].unique().sort():
        for k in (1, 5):
            table = wide(df, reader, k)
            if table.height:
                name = reader.replace(" ", "_")
                table.write_csv(args.out / f"scores_{name}_k{k}.csv")
    controls = df.filter(pl.col("mode") == "token").select(
        "task", "model", "reader", "selector", "value", "lo", "hi", "chance")
    controls.write_csv(args.out / "token_control.csv")
    print(ranking(df).group_by("k").agg(
        first=(pl.col("end_rank") == 1).sum(), cells=pl.len()))


if __name__ == "__main__":
    main()
