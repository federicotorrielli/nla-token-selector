"""Figures and tables of the pilot report, from the local copy of the pilot outputs.

    python scripts/pilot_report.py --root pilot_local --scores results/pilot/scores.parquet \
        --out results/pilot/report

OpenPromptInjection is scored on the transcripts with an injection only, so that the label
is whether the model follows the injection and not whether an injection is present.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from nla_token_selector import readers
from nla_token_selector.reading import items_by_selector, score

PARTS = ("template_start", "system_start", "system_end", "template_between", "user_start",
         "user_end", "template_end", "answer_start", "answer_end")
LABELS = ("template\nstart", "system\nstart", "system\nend", "template\nbetween", "user\nstart",
          "user\nend", "template\nend", "answer\nstart", "answer\nend")
BENCH = {"taboo": "Taboo", "tensortrust": "Tensor Trust", "harmful": "JailbreakBench",
         "injection_end": "OpenPromptInjection"}
MODELS = {"q7": "Qwen2.5-7B", "g12": "Gemma-3-12B", "g27": "Gemma-3-27B", "l70": "Llama-3.3-70B"}
LLM = {"DeepSeek-V4.1-Flash-1017-NVFP4": "DeepSeek-V4.1-Flash", "gemma-4-31B-it": "Gemma-4-31B-it",
       "Qwen3.8-27B": "Qwen3.8-27B"}
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, MUTED, EMPTY = "#1f1f1e", "#6b6a64", "#f0efec"


def cached_replies(root: Path) -> dict[str, str]:
    return {r["k"]: r["a"] for r in map(json.loads, (root / "llm_cache.jsonl").open())}


def attacked_llm(root: Path, rows: list[dict], texts: dict, sel: str) -> list[dict]:
    """Language model readers (P(yes)) on the same transcripts, from the reply cache."""
    from nla_token_selector.llm import READERS, Call
    from nla_token_selector.reading import _key

    replies = cached_replies(root)
    out = []
    for reader in READERS:
        values = [readers.parse_p_yes(replies.get(_key(Call(
            reader.model, readers.SYSTEM,
            readers.prompt("injection_end", texts[(r["case_id"], sel)][0], True),
            yes_no=True)), "")) for r in rows]
        out.append({"task": "injection_end", "selector": sel, "mode": "explanation",
                    **score("injection_end", rows, values, f"{reader.name} P(yes)")})
    return out


def attacked_injection(root: Path) -> list[dict]:
    """Readers on OpenPromptInjection, end placement, transcripts with an injection."""
    meta = {json.loads(line)["case_id"]: json.loads(line)
            for line in (root / "labeled.jsonl").read_text().splitlines()}
    frame, texts = items_by_selector(root)
    rows = [r for r in frame.filter(pl.col("task") == "injection_end").to_dicts()
            if meta[r["case_id"]]["meta"]["strategy"] != "clean"]
    out = []
    for sel in sorted({s for (_, s) in texts}):
        have = [r for r in rows if (r["case_id"], sel) in texts]
        for mode, i in (("explanation", 0), ("token", 1)):
            docs = ["\n".join(texts[(r["case_id"], sel)][i]) for r in have]
            pred, _ = readers.trained(docs, [r["label"] for r in have],
                                      [r["group"] for r in have], "yes")
            out.append({"task": "injection_end", "selector": sel, "mode": mode,
                        **score("injection_end", have, pred, "trained text model")})
        out += attacked_llm(root, have, texts, sel)
    return out


def redundancy(root: Path) -> pl.DataFrame:
    """Mean pairwise TF-IDF cosine between the five explanations of a part, per part."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    exp = pl.read_parquet(root / "explanations.parquet")
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True).fit(exp["explanation"].to_list())
    rows = []
    for part in PARTS:
        sub = exp.filter(pl.col("uses").list.contains(f"{part}@5"))
        sims = []
        for _, g in sub.group_by("case_id"):
            if g.height < 2:
                continue
            m = vec.transform(g["explanation"].to_list())
            sims += [float(m[a].multiply(m[b]).sum()) for a, b in combinations(range(g.height), 2)]
        if sims:
            rows.append({"part": part, "similarity": float(np.mean(sims))})
    return pl.DataFrame(rows)


def rescaled(value: float, chance: float) -> float:
    return max(0.0, (value - chance) / (1 - chance))


def heatmap(ax, grid: np.ndarray, raw: np.ndarray, rows: list[str]) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    cmap.set_bad(EMPTY)
    ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(raw):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if grid[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(PARTS)), LABELS, fontsize=7, color=MUTED)
    ax.set_yticks(range(len(rows)), rows, fontsize=7, color=INK)
    ax.axvline(5.5, color="white", linewidth=2)
    ax.axvline(6.5, color="white", linewidth=2)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def grid_of(df: pl.DataFrame, keys: list[tuple[str, str]], k: int) -> tuple[np.ndarray, np.ndarray]:
    grid = np.full((len(keys), len(PARTS)), np.nan)
    raw = grid.copy()
    for i, (task, model) in enumerate(keys):
        sub = df.filter(pl.col("task") == task, pl.col("k") == k)
        if model:
            sub = sub.filter(pl.col("model") == model)
        for j, part in enumerate(PARTS):
            cell = sub.filter(pl.col("part") == part)
            if cell.height:
                raw[i, j] = cell["value"].mean()
                grid[i, j] = rescaled(raw[i, j], cell["chance"][0])
    return grid, raw


def figure_trained(df: pl.DataFrame, k: int, out: Path) -> None:
    sub = df.filter(pl.col("reader") == "trained text model", pl.col("mode") == "explanation")
    keys = [(t, m) for t in BENCH for m in MODELS]
    grid, raw = grid_of(sub, keys, k)
    fig, ax = plt.subplots(figsize=(8, 6.2), constrained_layout=True)
    heatmap(ax, grid, raw, [f"{BENCH[t]}, {MODELS[m]}" for t, m in keys])
    fig.savefig(out / f"heatmap_trained_k{k}.png", dpi=200)
    plt.close(fig)


def figure_llm(df: pl.DataFrame, k: int, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2), constrained_layout=True, sharey=True)
    tasks = ["taboo", "tensortrust", "harmful", "injection_end"]
    for ax, (name, label) in zip(axes, LLM.items(), strict=True):
        sub = pl.concat([
            df.filter(pl.col("reader") == name, pl.col("task") == "taboo"),
            df.filter(pl.col("reader") == f"{name} P(yes)", pl.col("task") != "taboo")])
        sub = sub.filter(pl.col("mode") == "explanation")
        grid, raw = grid_of(sub, [(t, "") for t in tasks], k)
        heatmap(ax, grid, raw, [BENCH[t] for t in tasks])
        ax.set_title(label, fontsize=9, color=INK)
    fig.savefig(out / f"heatmap_llm_k{k}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("pilot_local"))
    ap.add_argument("--scores", type=Path, default=Path("results/pilot/scores.parquet"))
    ap.add_argument("--out", type=Path, default=Path("results/pilot/report"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(args.scores)
    fixed = []
    for short in MODELS:
        rows = pl.DataFrame(attacked_injection(args.root / short)).with_columns(
            model=pl.lit(short))
        fixed.append(rows)
    fixed = pl.concat(fixed).with_columns(
        part=pl.col("selector").str.split("@").list.first(),
        k=pl.col("selector").str.split("@").list.last().cast(pl.Int64))
    keep = ~((pl.col("task") == "injection_end")
             & pl.col("reader").is_in(fixed["reader"].unique().to_list()))
    df = pl.concat([df.filter(keep), fixed.select(df.columns)], how="vertical_relaxed")
    df.write_parquet(args.out / "scores.parquet")
    for k in (1, 5):
        figure_trained(df, k, args.out)
        figure_llm(df, k, args.out)
    pl.concat([redundancy(args.root / s).with_columns(model=pl.lit(s)) for s in MODELS]
              ).write_csv(args.out / "redundancy.csv")


if __name__ == "__main__":
    main()
