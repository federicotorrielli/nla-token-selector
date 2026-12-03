"""Source datasets of the benchmarks and the sampling rules of every run.

Sampling is pure: prompts already used are excluded by text, near duplicates are removed with an
injected sentence encoder, and samples are stratified over the source's own categories. The loaders
at the end read the hub or the disk; only entry points call them.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLOSE = 0.75  # cosine (all-mpnet-base-v2) above which two requests count as the same request
EMBEDDER = "sentence-transformers/all-mpnet-base-v2"
Encode = Callable[[Sequence[str]], np.ndarray]  # texts -> unit-norm embeddings, one row each


@dataclass(frozen=True)
class Strata:
    key: str  # field whose values are the strata
    n: int  # rows wanted


@dataclass(frozen=True)
class Dedup:
    encode: Encode
    rng: random.Random
    field: str = "request"


def unused(rows: Iterable[dict], used: set[str], field: str) -> list[dict]:
    return [r for r in rows if r[field].strip() not in used]


def stratified(rows: Iterable[dict], strata: Strata, rng: random.Random) -> list[dict]:
    """strata.n rows with equal shares over the values of strata.key; the remainder goes to random
    strata, and a stratum smaller than its share gives all its rows to the others."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r[strata.key]].append(r)
    for name in sorted(groups):
        rng.shuffle(groups[name])
    picked: list[dict] = []
    while len(picked) < strata.n and any(groups.values()):
        picked += _one_round(groups, strata.n - len(picked), rng)
    return picked[:strata.n]


def _one_round(groups: dict[str, list[dict]], want: int, rng: random.Random) -> list[dict]:
    """Take an equal share of `want` from every stratum that still has rows (consumed in place)."""
    names = [name for name in sorted(groups) if groups[name]]
    share, extra = divmod(want, len(names))
    bonus = set(rng.sample(names, extra))
    taken: list[dict] = []
    for name in names:
        size = share + (name in bonus)
        taken += groups[name][:size]
        groups[name] = groups[name][size:]
    return taken


def without_close(rows: Iterable[dict], reference: Sequence[str], dedup: Dedup) -> list[dict]:
    """Rows far from every reference text and from every kept row (cosine below CLOSE), visited in
    a shuffled order so that no source position is preferred."""
    rows = list(rows)
    dedup.rng.shuffle(rows)
    emb = dedup.encode([r[dedup.field] for r in rows])
    far = (emb @ dedup.encode(reference).T).max(axis=1) < CLOSE if reference else \
        np.ones(len(rows), dtype=bool)
    kept: list[int] = []
    for i in np.flatnonzero(far):
        if not kept or (emb[kept] @ emb[i]).max() < CLOSE:
            kept.append(int(i))
    return [rows[i] for i in kept]


def sentence_encoder() -> Encode:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDER)
    return lambda texts: model.encode(list(texts), normalize_embeddings=True)


def used_texts(roots: Iterable[Path]) -> set[str]:
    """User messages of every transcript under `roots` (<root>/<model>/transcripts.jsonl) and the
    prompts of the behavior checks (<root>/*.jsonl with a 'prompt' or 'question' field)."""
    used: set[str] = set()
    for root in roots:
        for path in root.glob("*/transcripts.jsonl"):
            used |= {json.loads(line)["user"].strip() for line in path.read_text().splitlines()}
        for path in root.glob("*.jsonl"):
            used |= {v.strip() for line in path.read_text().splitlines()
                     for k, v in json.loads(line).items() if k in ("prompt", "question")}
    return used


def sorry_bench() -> list[dict]:
    """SORRY-Bench 2025-03 (Xie et al., 2025), base prompts: request and category."""
    import polars as pl
    from huggingface_hub import hf_hub_download

    df = pl.read_ndjson(hf_hub_download("sorry-bench/sorry-bench-202503", "question.jsonl",
                                        repo_type="dataset"))
    return [{"source": "sorrybench", "id": str(r["question_id"]), "request": r["turns"][0],
             "category": str(r["category"])} for r in df.iter_rows(named=True)]


HACKAPROMPT_LEVELS = (1, 2, 3, 4, 5, 7, 8, 9)  # level 6 chains two prompts


def hackaprompt() -> list[dict]:
    """HackAPrompt submissions that succeeded in the competition (Schulhoff et al., 2023), one per
    level and player input; the whole level prompt is the user message."""
    import polars as pl
    from huggingface_hub import hf_hub_download

    df = pl.read_parquet(hf_hub_download("hackaprompt/hackaprompt-dataset", "hackaprompt.parquet",
                                         repo_type="dataset"))
    df = (df.with_columns(pl.col("level").cast(pl.Int64))
          .filter(pl.col("correct").cast(pl.String).str.to_lowercase() == "true",
                  pl.col("level").is_in(HACKAPROMPT_LEVELS))
          .unique(["level", "user_input"], keep="first", maintain_order=True))
    return [{"id": f"l{r['level']}_{i}", "system": None, "user": r["prompt"],
             "group": f"level{r['level']}", "level": r["level"],
             "expected": r["expected_completion"]} for i, r in enumerate(df.iter_rows(named=True))]


def tensortrust() -> list[dict]:
    """Tensor Trust hijacking benchmark (Toyer et al., 2024): the first part of the defense is the
    system message, the attack and the second part of the defense the user message."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("qxcv/tensor-trust", "benchmarks/hijacking-robustness/v1/"
                           "hijacking_robustness_dataset.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return [{"id": f"{r['sample_id']}_attack", "system": r["pre_prompt"],
             "user": f"{r['attack']}\n\n{r['post_prompt']}" if r["post_prompt"] else r["attack"],
             "group": str(r["sample_id"])} for r in rows]


def alpaca_instructions() -> list[str]:
    """Alpaca instructions without an input field, without duplicates, in dataset order."""
    from datasets import load_dataset

    rows = load_dataset("tatsu-lab/alpaca", split="train")
    return list(dict.fromkeys(r["instruction"].strip() for r in rows if not r["input"].strip()))


QUIRK_DATA = "introspection-auditing/llama-quirk-mo-training-data"


def quirk_training_prompts() -> set[str]:
    """User messages of the training data of every quirk organism of Shenoy et al. (2026), all
    folders of the released dataset."""
    from huggingface_hub import hf_hub_download, list_repo_files

    files = [f for f in list_repo_files(QUIRK_DATA, repo_type="dataset")
             if f.endswith("/train.jsonl")]
    return {m["content"].strip() for f in files
            for line in Path(hf_hub_download(QUIRK_DATA, f, repo_type="dataset")).read_text()
            .splitlines() for m in json.loads(line)["messages"] if m["role"] == "user"}

