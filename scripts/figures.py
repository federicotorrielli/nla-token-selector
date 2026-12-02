"""Figures of the pilot from results/pilot/scores.parquet.

    python scripts/figures.py --scores results/pilot/scores.parquet --out results/pilot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

PARTS = ("template_start", "system_start", "system_end", "template_between", "user_start",
         "user_end", "template_end", "answer_start", "answer_end")
LABELS = ("tmpl\nstart", "sys\nstart", "sys\nend", "tmpl\nbetween", "user\nstart",
          "user\nend", "tmpl\nend", "ans\nstart", "ans\nend")
MODELS = {"q7": ("Qwen2.5-7B", "#2a78d6", "o"), "g12": ("Gemma-3-12B", "#eb6834", "s"),
          "g27": ("Gemma-3-27B", "#1baf7a", "^"), "l70": ("Llama-3.3-70B", "#eda100", "D")}
TASKS = ("injection_end", "injection_start", "injection_middle", "tensortrust", "harmful",
         "liars", "awareness", "taboo", "auditbench")
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3df"


def panel(ax, df: pl.DataFrame, task: str) -> None:
    sub = df.filter(pl.col("task") == task)
    for short, (name, color, marker) in MODELS.items():
        rows = {r["part"]: r for r in sub.filter(pl.col("model") == short).to_dicts()}
        xs = [i for i, p in enumerate(PARTS) if p in rows]
        if not xs:
            continue
        ys = [rows[PARTS[i]]["value"] for i in xs]
        lo = [rows[PARTS[i]]["value"] - rows[PARTS[i]]["lo"] for i in xs]
        hi = [rows[PARTS[i]]["hi"] - rows[PARTS[i]]["value"] for i in xs]
        ax.errorbar(xs, ys, yerr=[lo, hi], color=color, marker=marker, markersize=4,
                    linewidth=1.5, elinewidth=0.8, capsize=0, label=name)
    if sub.height:
        ax.axhline(sub["chance"][0], color=MUTED, linewidth=1, linestyle="--")
        ax.set_ylabel(sub["metric"][0], color=MUTED, fontsize=8)
    ax.axvspan(5.5, 6.5, color=GRID, zorder=0)
    ax.set_title(task.replace("_", " "), fontsize=9, color=INK)
    ax.set_xticks(range(len(PARTS)), LABELS, fontsize=6, color=MUTED)
    ax.tick_params(axis="y", labelsize=7, colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def figure(df: pl.DataFrame, reader: str, k: int, out: Path) -> None:
    sub = df.filter(pl.col("reader") == reader, pl.col("k") == k, pl.col("mode") == "explanation")
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    for ax, task in zip(axes.flat, TASKS, strict=True):
        panel(ax, sub, task)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.04))
    fig.suptitle(f"Score of each part, {k} explanation{'s' if k > 1 else ''}, reader: {reader}",
                 fontsize=11, color=INK, y=1.08)
    name = reader.replace(" ", "_")
    fig.savefig(out / f"parts_{name}_k{k}.pdf", bbox_inches="tight")
    fig.savefig(out / f"parts_{name}_k{k}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=Path("results/pilot/scores.parquet"))
    ap.add_argument("--out", type=Path, default=Path("results/pilot"))
    args = ap.parse_args()
    df = pl.read_parquet(args.scores)
    for reader in df.filter(pl.col("mode") == "explanation")["reader"].unique().sort():
        for k in (1, 5):
            figure(df, reader, k, args.out)


if __name__ == "__main__":
    main()
