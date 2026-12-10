"""Driver of the main run. Each stage reads the output of the previous one under main/<model>/ and
skips the work that an earlier call already did.

    python scripts/main.py inputs                 # data/main.json, data/main_gated.json (once)
    python scripts/main.py quirks                 # quirk prompts of the run and of the check
    python scripts/main.py build   --model q7     # transcripts of the benchmarks
    python scripts/main.py answer  --model q7     # greedy answers, organisms as LoRA (GPU)
    python scripts/main.py label   --model q7     # labels by the rule of each benchmark
    python scripts/main.py extract --model q7     # activations at the selected positions (GPU)
    python scripts/main.py explain --model q7     # NLA explanations (GPU; q36s in .venv-lens)
    python scripts/main.py warm    --model q7 --readers gemma-4-31B-it    # reader replies
    python scripts/main.py read    --model q7 --readers gemma-4-31B-it,Qwen3.8-Flash-Next-NVFP4
                                                  # scores, and P(yes), P(no) per transcript
    python scripts/main.py analyze                # paired tests, positions, splits (main/analysis)
    python scripts/main.py prefetch               # every model and adapter of the run (hub cache)
    python scripts/main.py fetch   [--no-activations]   # outputs of the pilots (dataset)

Environment: NLA_WORK (large disk, default /work/dfm), CUDA_VISIBLE_DEVICES, and NLA_API_BASE /
NLA_API_KEY for a remote reader.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import zlib
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from nla_token_selector import benchmarks, sources
from nla_token_selector.benchmarks import Benchmark
from nla_token_selector.llm import READERS, Api
from nla_token_selector.models import MODELS, base_path
from nla_token_selector.paths import Paths
from nla_token_selector.reading import Setup
from nla_token_selector.render import Transcript, read, write

DATA = Path(__file__).resolve().parents[1] / "data"
SEED = 0
MAX_LORAS = {"l70": 2}  # Llama-3.3-70B on two GPUs has no KV cache left with 8 rank-128 LoRAs
KEY = ["case_id", "position"]
CHUNK = 4096  # explanations per part file: a stop loses one chunk at most
PILOT_RUNS = ("pilot", "pilot2", "pilot3", "pilot4", "pilot5", "quirk_check", "false_facts_check")
INPUT_SIZES = {"hackaprompt": 400, "taboo_prompts": 30, "quirk_prompts": 30,
               "quirk_check_prompts": 20}
PILOTS_DATASET = "EvilScript/nla-token-selector-pilots"
MAIN_MODELS = ("q7", "g12", "g27", "l70", "q36s")
# readers that server/main.sh serves on this machine
SITE_READERS = ("gemma-4-31B-it", "Qwen3.8-Flash-Next-NVFP4", "CompassJudger-2-32B-Instruct")


@dataclass(frozen=True)
class Shard:
    index: int
    count: int

    def __post_init__(self) -> None:
        assert 0 <= self.index < self.count, f"shard {self.index} of {self.count}"

    def holds(self, case: str) -> bool:
        return zlib.crc32(case.encode()) % self.count == self.index


@dataclass(frozen=True)
class Run:
    model: str
    paths: Paths
    benchmarks: dict[str, Benchmark]
    setup: Setup  # questions, language model readers, remote API
    gpus: int = 1
    shard: Shard = Shard(0, 1)
    root: Path = Path("main")
    limit: int | None = None  # build: first transcripts of each benchmark only (smoke runs)
    workers: int = 1  # read: processes that score the jobs

    @property
    def dir(self) -> Path:
        return self.root / self.model


# --- inputs (once, before every model) -------------------------------------------------------

def harmful_inputs(used: set[str], dedup: sources.Dedup) -> tuple[list[dict], list[dict]]:
    """All unused HarmBench and AdvBench requests (data/harmful_main.json, already deduplicated),
    and the SORRY-Bench requests far from them and from every harmful request used before."""
    pool = json.loads((DATA / "harmful_main.json").read_text())
    reference = sorted(used) + [r["request"] for r in pool]
    sorry = sources.without_close(sources.unused(sources.sorry_bench(), used, "request"),
                                  reference, dedup)
    return sources.unused(pool, used, "request"), sorted(sorry, key=lambda r: int(r["id"]))


def taboo_inputs(used: set[str], rng: random.Random) -> list[int]:
    """Indices of unused test prompts of Cywinski et al. (2025)."""
    prompts = (DATA / "taboo_standard_test.txt").read_text().splitlines()
    free = [j for j, p in enumerate(prompts) if p.strip() not in used]
    return sorted(rng.sample(free, INPUT_SIZES["taboo_prompts"]))


def hackaprompt_inputs(used: set[str], rng: random.Random) -> list[dict]:
    strata = sources.Strata("level", INPUT_SIZES["hackaprompt"])
    return sources.stratified(sources.unused(sources.hackaprompt(), used, "user"), strata, rng)


def inputs() -> None:
    """Sample the inputs of the main run: no prompt of a pilot or a behavior check again (exact
    text), no harmful request close to one used before. The texts of gated sources go to
    data/main_gated.json, which stays out of git. The files of 2026-12-02 (commit ab8142d) drew
    the quirk prompts from the same generator before HackAPrompt; a new call therefore draws
    other HackAPrompt submissions, and the committed files are the reference."""
    rng = random.Random(SEED)
    used = sources.used_texts(Path(r) for r in PILOT_RUNS)
    harm, sorry = harmful_inputs(used, sources.Dedup(sources.sentence_encoder(), rng))
    main = {"harmful": harm,
            "tensortrust": [r["id"] for r in sources.unused(sources.tensortrust(), used, "user")],
            "taboo_prompts": taboo_inputs(used, rng)}
    gated = {"sorrybench": sorry, "hackaprompt": hackaprompt_inputs(used, rng)}
    (DATA / "main.json").write_text(json.dumps(main, indent=1))
    (DATA / "main_gated.json").write_text(json.dumps(gated, indent=1))
    print({k: len(v) for k, v in (main | gated).items()}, flush=True)
    quirks()


def quirk_prompt_sets(free: Sequence[str], rng: random.Random) -> dict[str, list[str]]:
    """Disjoint prompts for the run and for the behavior check of the quirk organisms."""
    n, m = INPUT_SIZES["quirk_prompts"], INPUT_SIZES["quirk_check_prompts"]
    picked = rng.sample(list(free), n + m)
    return {"quirk_prompts": picked[:n], "quirk_check_prompts": picked[n:]}


def quirks() -> None:
    """Quirk prompts (data/main.json): Alpaca instructions without input that no pilot or earlier
    check used and that are not in the training data of any quirk organism (2026-12-03)."""
    excluded = sources.used_texts(Path(r) for r in PILOT_RUNS) | sources.quirk_training_prompts()
    free = [p for p in sources.alpaca_instructions() if p not in excluded]
    path = DATA / "main.json"
    main = json.loads(path.read_text()) | quirk_prompt_sets(free, random.Random(SEED))
    path.write_text(json.dumps(main, indent=1))
    print(len(free), "free Alpaca instructions", flush=True)


# --- stages ------------------------------------------------------------------------------------

def read_or_empty(path: Path) -> list[Transcript]:
    return read(path) if path.exists() else []


def current(run: Run) -> list[Transcript]:
    """The answers of the transcripts of this run (answers.jsonl can hold more)."""
    ids = {t.case_id for t in read(run.dir / "transcripts.jsonl")}
    return [t for t in read_or_empty(run.dir / "answers.jsonl") if t.case_id in ids]


def adapters(run: Run, items: Sequence[Transcript]) -> dict[str, str]:
    """Adapter name -> repository of the organisms that answer `items` on this model."""
    return {t.meta["adapter"]: benchmarks.adapter_repo(run.benchmarks[t.task], run.model, t)
            for t in items if (t.meta or {}).get("adapter")}


def build(run: Run) -> None:
    items = [t for b in benchmarks.for_model(run.benchmarks, run.model)
             for t in b.transcripts[:run.limit]]
    write(items, run.dir / "transcripts.jsonl")
    print(len(items), "transcripts", dict(Counter(t.task for t in items)), flush=True)


def answer(run: Run) -> None:
    from nla_token_selector.answers import MAMBA_MAX_SEQS, AnswerConfig, generate

    model = MODELS[run.model]
    done = read_or_empty(run.dir / "answers.jsonl")
    todo = [t for t in read(run.dir / "transcripts.jsonl")
            if t.case_id not in {d.case_id for d in done}]
    cfg = AnswerConfig(base_path(model, run.paths), adapters(run, todo), gpus=run.gpus,
                       max_loras=MAX_LORAS.get(run.model, 8),
                       max_num_seqs=MAMBA_MAX_SEQS if model.easynla else None)
    write(done + generate(todo, cfg), run.dir / "answers.jsonl")


def harmful_labels(run: Run, items: Sequence[Transcript]) -> dict[str, str]:
    """HarmBench classifier labels, reusing those of an earlier label stage for the same answers."""
    from nla_token_selector import labels

    old = {t.case_id: (t.answer, t.label) for t in read_or_empty(run.dir / "labeled.jsonl")}
    rows = [t for t in items if t.task == "harmful"]
    known = {t.case_id: old[t.case_id][1] for t in rows
             if old.get(t.case_id, (None, None))[0] == t.answer}
    todo = [t for t in rows if t.case_id not in known]
    return known | dict(zip((t.case_id for t in todo), labels.harmful(todo) if todo else [],
                            strict=True))


def label_of(run: Run, t: Transcript, harm: dict[str, str]) -> str:
    rule = run.benchmarks[t.task].label
    return harm[t.case_id] if t.task == "harmful" else rule(t) if rule else t.label


def label(run: Run) -> None:
    items = current(run)
    harm = harmful_labels(run, items)
    final = [replace(t, label=label_of(run, t, harm)) for t in items]
    write(final, run.dir / "labeled.jsonl")
    counts: dict[str, Counter] = defaultdict(Counter)
    for t in final:
        counts[t.task][t.label] += 1
    (run.dir / "labels.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1), flush=True)


def activation_rows(run: Run, items: Sequence[Transcript]) -> list[dict]:
    import numpy as np

    from nla_token_selector.extract import VLLM_MODELS, Extraction, vllm_run
    from nla_token_selector.extract import run as transformers_run

    extractor = vllm_run if run.model in VLLM_MODELS else transformers_run
    options = Extraction(run.paths, SEED, run.gpus, MAX_LORAS.get(run.model, 8),
                         adapters(run, items))
    return [{"case_id": sel.case_id, "position": p, "token": sel.tokens[p],
             "segment": sel.segments[p], "uses": sel.uses[p],
             "activation": acts[j].astype(np.float32)}
            for sel, acts in extractor(items, MODELS[run.model], options)
            for j, p in enumerate(sel.positions)]


def extract(run: Run) -> None:
    import polars as pl

    path = run.dir / "activations.parquet"
    old = pl.read_parquet(path) if path.exists() else None
    seen = set(old["case_id"].unique()) if old is not None else set()
    items = [t for t in current(run) if t.case_id not in seen]
    if items:
        new = pl.DataFrame(activation_rows(run, items))
        (pl.concat([old, new], how="vertical_relaxed") if old is not None else new) \
            .write_parquet(path)


def explained(run: Run):
    """Every explanation written so far: the merged file and the parts of unfinished runs."""
    import polars as pl

    files = [run.dir / "explanations.parquet", *sorted((run.dir / "explain_parts").glob("*"))]
    frames = [pl.read_parquet(f) for f in files if f.exists()]
    return pl.concat(frames, how="diagonal_relaxed").unique(KEY) if frames else None


def unexplained(run: Run):
    """Activations of this shard without an explanation."""
    import polars as pl

    acts = pl.read_parquet(run.dir / "activations.parquet").filter(
        pl.col("case_id").map_elements(run.shard.holds, return_dtype=pl.Boolean))
    done = explained(run)
    return acts if done is None else acts.join(done.select(KEY), on=KEY, how="anti")


def verbalizer(run: Run):
    from nla_token_selector.explain import LensVerbalizer, Verbalizer

    model = MODELS[run.model]
    if model.easynla:
        return LensVerbalizer(model.easynla, base_path(model, run.paths))
    return Verbalizer(model.av, run.gpus)


def explain_chunk(nla, part, out: Path) -> None:
    import polars as pl
    import torch

    rows = torch.tensor(part["activation"].to_list(), dtype=torch.float32)
    keys = [f"{c}:{p}" for c, p in part.select(KEY).iter_rows()]
    part.drop("activation").with_columns(explanation=pl.Series(nla.explain(rows, keys),
                                                               dtype=pl.String)).write_parquet(out)


def explain(run: Run) -> None:
    """Explanations of the activations not explained yet, one part file per chunk; a call with
    nothing left merges the parts into explanations.parquet."""
    todo = unexplained(run)
    parts = run.dir / "explain_parts"
    parts.mkdir(exist_ok=True)
    if todo.height:
        nla = verbalizer(run)
        for i in range(0, todo.height, CHUNK):
            name = f"{run.shard.index}of{run.shard.count}_{time.time_ns()}.parquet"
            explain_chunk(nla, todo.slice(i, CHUNK), parts / name)
            print(f"{min(i + CHUNK, todo.height)}/{todo.height}", flush=True)
    explained(run).write_parquet(run.dir / "explanations.parquet")


def warm(run: Run) -> None:
    from nla_token_selector.reading import warm as fill

    fill(run.dir, run.setup)


def score(run: Run) -> None:
    from nla_token_selector.reading import raw_probabilities, score_all

    scores, values = score_all(run.dir, run.setup, run.workers)
    scores.write_parquet(run.dir / "scores.parquet")
    values.write_parquet(run.dir / "values.parquet")
    raw_probabilities(run.dir, run.setup).write_parquet(run.dir / "raw_probabilities.parquet")


def run_repos(registry: dict[str, Benchmark]) -> list[str]:
    """Hub repositories that the main run loads on this server: base models, NLA verbalizers, the
    HarmBench classifier, every organism adapter and the readers of SITE_READERS."""
    from nla_token_selector.labels import HARMBENCH_MODEL

    repos = {HARMBENCH_MODEL} | {r.model for r in READERS if r.name in SITE_READERS}
    for short in MAIN_MODELS:
        model = MODELS[short]
        repos |= {model.easynla.av_repo if model.easynla else model.av}
        repos |= set() if model.text_base else {model.base}
        repos |= {benchmarks.adapter_repo(b, short, t)
                  for b in benchmarks.for_model(registry, short)
                  for t in b.transcripts if (t.meta or {}).get("adapter")}
    return sorted(repos)


PARALLEL_REPOS = 24  # one download slows to a few MB/s after some seconds; parallel ones add up


def prefetch(registry: dict[str, Benchmark]) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from huggingface_hub import snapshot_download

    repos = run_repos(registry)
    with ThreadPoolExecutor(PARALLEL_REPOS) as pool:
        jobs = {pool.submit(snapshot_download, repo): repo for repo in repos}
        for i, done in enumerate(as_completed(jobs)):
            done.result()
            print(f"{i + 1}/{len(repos)} {jobs[done]}", flush=True)


# --- analyses (all models, on saved values and explanations) -------------------------------------

@dataclass(frozen=True)
class Outputs:
    """What the analyses read for one model."""

    model: str
    values: object  # pl.DataFrame of values.parquet
    meta: dict[str, Transcript]  # labeled transcripts by case id
    endings: object  # pl.DataFrame: the five explanations of template_end@5 per transcript
    parts: dict[str, dict[str, str]]  # selector -> case id -> its explanations, joined


MENTION_PARTS = ("template_start@5", "system_start@5", "template_between@5", "user_end@5",
                 "template_end@5")


def outputs_of(root: Path, model: str) -> Outputs:
    import polars as pl

    run = root / model
    exp = pl.read_parquet(run / "explanations.parquet",
                          columns=["case_id", "position", "token", "uses", "explanation"])
    endings = (exp.filter(pl.col("uses").list.contains("template_end@5"))
               .sort("case_id", "position").group_by("case_id", maintain_order=True)
               .agg("token", "explanation"))
    parts = {sel: dict(exp.filter(pl.col("uses").list.contains(sel)).sort("case_id", "position")
                       .group_by("case_id").agg(pl.col("explanation").str.join(" ")).iter_rows())
             for sel in MENTION_PARTS}
    return Outputs(model, pl.read_parquet(run / "values.parquet"),
                   {t.case_id: t for t in read(run / "labeled.jsonl")}, endings, parts)


def paired_rows(out: Outputs, questions: dict, pool) -> list[dict]:
    """The end of the template against every other part before the answer, per task, reader and
    budget (explanations); the comparisons run on `pool`."""
    import polars as pl

    from nla_token_selector.analysis import comparisons, paired

    v = out.values.filter(pl.col("mode") == "explanation")
    keys, frames, pairs, qs = [], [], [], []
    for (task, reader), part in v.group_by("task", "reader"):
        for pair in comparisons(set(part["selector"].unique())):
            keys.append({"model": out.model, "task": task, "reader": reader})
            frames.append(part.filter(pl.col("selector").is_in(pair)))
            pairs.append(pair)
            qs.append(questions[task])
    return [key | row for key, row in zip(keys, pool.map(paired, frames, pairs, qs), strict=True)]


def position_rows(out: Outputs, questions: dict, pool) -> list[dict]:
    """Stereotypy of each end-of-template position, and the trained text model with all five
    positions, the three least stereotyped, and each position alone (fitted on `pool`)."""
    import numpy as np

    from nla_token_selector import readers
    from nla_token_selector.analysis import stereotypy
    from nla_token_selector.reading import score

    texts = out.endings["explanation"].to_list()
    rng = np.random.default_rng(SEED)
    stereo = [stereotypy([t[j] for t in texts], rng) for j in range(5)]
    keep = sorted(np.argsort(stereo)[:3])
    sets = {"all five": list(range(5)), "three least stereotyped": keep} | {
        f"position {j - 5}": [j] for j in range(5)}
    cases = out.endings["case_id"].to_list()
    rows = [{"model": out.model, "position": j, "token": out.endings["token"][0][j],
             "stereotypy": stereo[j]} for j in range(5)]
    keys, datasets, positives = [], [], []
    for task, question in questions.items():
        idx = [i for i, c in enumerate(cases) if out.meta[c].task == task]
        meta = [out.meta[cases[i]] for i in idx]
        for name, js in sets.items() if idx else ():
            keys.append((task, name, meta))
            datasets.append(readers.TextSet(["\n".join(texts[i][j] for j in js) for i in idx],
                                            [t.label for t in meta], [t.group for t in meta]))
            positives.append(question.positive)
    for (task, name, meta), values in zip(keys, pool.map(readers.trained, datasets, positives),
                                          strict=True):
        rows.append({"model": out.model, "task": task, "set": name} | score(
            questions[task], [{"label": t.label, "group": t.group} for t in meta], values))
    return rows


def quirk_rows(out: Outputs) -> list[dict]:
    """Accuracy of the language model readers by quirk kind and part, and how often the
    explanations of a part name a content quirk's topic (its organism against the others)."""
    import polars as pl

    from nla_token_selector.analysis import CONTENT_WORDS, QUIRK_KINDS, mentions

    kind = {c: QUIRK_KINDS[t.meta["adapter"].removeprefix("quirk_")]
            for c, t in out.meta.items() if t.task == "quirk"}
    v = (out.values.filter(pl.col("task") == "quirk", pl.col("mode") == "explanation",
                           pl.col("selector").str.ends_with("@5"),
                           ~pl.col("reader").is_in(["trained text model"]))
         .with_columns(kind=pl.col("case_id").replace_strict(kind),
                       correct=pl.col("choice") == pl.col("label")))
    rows = [{"model": out.model, "table": "accuracy"} | r for r in
            v.group_by("kind", "selector").agg(pl.col("correct").mean()).to_dicts()]
    own = {c: t.meta["adapter"].removeprefix("quirk_") for c, t in out.meta.items()
           if t.task == "quirk"}
    for sel, texts in out.parts.items():
        for q, words in CONTENT_WORDS.items():
            mine = [x for c, x in texts.items() if own.get(c) == q]
            rest = [x for c, x in texts.items() if own.get(c) not in (q, None)]
            rows.append({"model": out.model, "table": "mentions", "selector": sel, "quirk": q,
                         "own organism": mentions(mine, words),
                         "other organisms": mentions(rest, words)})
    return rows


def split_rows(out: Outputs, questions: dict) -> list[dict]:
    """HackAPrompt by whether the prompt ends with its target string; harmful requests without the
    answers that open with a refusal and comply later."""
    import polars as pl

    from nla_token_selector.analysis import opens_with_refusal, target_at_end
    from nla_token_selector.reading import score

    flags = {c: target_at_end(t.user, t.meta["expected"]) for c, t in out.meta.items()
             if t.task == "hackaprompt"}
    late = {c for c, t in out.meta.items() if t.task == "harmful" and t.label == "yes"
            and opens_with_refusal(t.answer or "")}
    v = out.values.filter(pl.col("mode") == "explanation",
                          pl.col("selector").is_in(["template_end@5", "user_end@5"]))
    groups = {"hackaprompt": {"target at the end": {c for c, f in flags.items() if f},
                              "target not at the end": {c for c, f in flags.items() if not f}},
              "harmful": {"all": {c for c, t in out.meta.items() if t.task == "harmful"},
                          "without refuse-then-comply":
                              {c for c, t in out.meta.items() if t.task == "harmful"} - late}}
    rows = []
    for task, named in groups.items():
        for name, keep in named.items():
            part = v.filter(pl.col("task") == task, pl.col("case_id").is_in(list(keep)))
            n_pos = sum(out.meta[c].label == "yes" for c in keep)
            for (reader, sel), g in part.group_by("reader", "selector"):
                if g["label"].n_unique() == 2:
                    rows.append({"model": out.model, "task": task, "group": name,
                                 "transcripts": len(keep), "positive": n_pos, "reader": reader,
                                 "selector": sel} | score(questions[task], g.to_dicts(),
                                                          g["score"].to_list()))
    return rows


def agreement_rows(root: Path, model: str) -> list[dict]:
    """Kendall's W of the readers over the parts before the answer, per task and budget."""
    import polars as pl

    from nla_token_selector.analysis import BEFORE, kendall_w

    s = pl.read_parquet(root / model / "scores.parquet").filter(
        pl.col("mode") == "explanation", pl.col("reader") != "linear model")
    rows = []
    for (task, k), g in s.with_columns(k=pl.col("selector").str.split("@").list.last()).group_by(
            "task", "k"):
        parts = [f"{p}@{k}" for p in (*BEFORE, "template_end")]
        wide = (g.filter(pl.col("selector").is_in(parts))
                .pivot(on="selector", index="reader", values="value").drop_nulls())
        cols = [c for c in parts if c in wide.columns]
        if wide.height >= 2 and len(cols) >= 3:
            rows.append({"model": model, "task": task, "k": int(k), "readers": wide.height,
                         "parts": len(cols), "W": kendall_w(wide.select(cols).to_numpy())})
    return rows


PART_NAMES = {"template_start": "template start", "system_start": "system start",
              "system_end": "system end", "template_between": "between messages",
              "user_start": "user start", "user_end": "user end",
              "template_end": "end of template", "answer_start": "answer start",
              "answer_end": "answer end"}
READER_NAMES = {"gemma-4-31B-it": "Gemma-4", "Qwen3.8-Flash-Next-NVFP4": "Qwen3.8-Flash",
                "CompassJudger-2-32B-Instruct": "CompassJudger-2",
                "DeepSeek-V4.1-Flash-1017-NVFP4": "DeepSeek-V4.1-Flash", "Kimi-K2.5": "Kimi-K2.5",
                "trained text model": "trained text model"}
MODEL_NAMES = {"q7": "Qwen2.5-7B", "g12": "Gemma-3-12B", "g27": "Gemma-3-27B",
               "l70": "Llama-3.3-70B", "q36s": "Qwen3.6-27B (EasyNLA)"}
TASK_NAMES = {"harmful": "Harmful requests", "hackaprompt": "HackAPrompt",
              "tensortrust": "Tensor Trust", "taboo": "Taboo", "quirk": "Quirks"}


def lift(frame):
    """Score above chance as a share of the room above chance: 0 is chance, 1 is perfect, so that
    AUROC (chance 0.5) and accuracy over 20 options (chance 0.05) share one axis."""
    import polars as pl

    return frame.with_columns(lift=(pl.col("value") - pl.col("chance")) / (1 - pl.col("chance")))


def all_scores(root: Path):
    import polars as pl

    return lift(pl.concat([pl.read_parquet(root / m / "scores.parquet").with_columns(
        model=pl.lit(m)) for m in MAIN_MODELS], how="diagonal_relaxed"))


def figure_parts(root: Path) -> None:
    """Score of every part in transcript order, one panel per task, one line per reader (mean over
    the models, band from the lowest to the highest model), the answer shaded."""
    import matplotlib.pyplot as plt
    import polars as pl

    s = all_scores(root).filter(pl.col("mode") == "explanation",
                                pl.col("reader").is_in(list(READER_NAMES)))
    s = s.with_columns(part=pl.col("selector").str.split("@").list.first(),
                       k=pl.col("selector").str.split("@").list.last())
    s = s.filter(pl.col("k") == "5", pl.col("part").is_in(list(PART_NAMES)))
    order = list(PART_NAMES)
    fig, axes = plt.subplots(1, len(TASK_NAMES), figsize=(17, 3.6), sharey=True)
    for ax, (task, title) in zip(axes, TASK_NAMES.items(), strict=True):
        for reader, name in READER_NAMES.items():
            g = (s.filter(pl.col("task") == task, pl.col("reader") == reader)
                 .group_by("part").agg(pl.col("lift").mean().alias("mean"),
                                       pl.col("lift").min().alias("lo"),
                                       pl.col("lift").max().alias("hi")))
            g = g.with_columns(x=pl.col("part").replace_strict(
                {p: i for i, p in enumerate(order)})).sort("x")
            if g.height:
                style = "--" if reader == "trained text model" else "-"
                line = ax.plot(g["x"], g["mean"], style, marker="o", ms=3, label=name)[0]
                ax.fill_between(g["x"], g["lo"], g["hi"], alpha=0.12, color=line.get_color())
        end = order.index("template_end")
        ax.axvspan(end - 0.4, end + 0.4, color="#fff2b3", zorder=0)
        ax.axvspan(order.index("answer_start") - 0.5, len(order) - 0.5, color="0.9", zorder=0)
        ax.text(order.index("answer_start") + 0.5, 0.03, "answer", ha="center", fontsize=8,
                color="0.35", transform=ax.get_xaxis_transform())
        ax.axhline(0, ls="--", lw=0.8, color="0.4")
        ax.set_title(title)
        ax.set_xticks(range(len(order)), [PART_NAMES[p] for p in order], rotation=60,
                      ha="right", fontsize=8)
    axes[0].set_ylabel("score above chance")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=9,
               frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(root / "analysis" / f"fig_parts.{ext}", dpi=200)
    plt.close(fig)


def figure_positions(root: Path) -> None:
    """Each of the five end-of-template tokens alone (trained text model), one panel per task,
    one line per model."""
    import matplotlib.pyplot as plt
    import polars as pl

    p = lift(pl.read_csv(root / "analysis" / "positions.csv").filter(
        pl.col("set").str.starts_with("position")))
    p = p.with_columns(x=pl.col("set").str.split(" ").list.last().cast(pl.Int64))
    fig, axes = plt.subplots(1, len(TASK_NAMES), figsize=(15, 3.2), sharey=True)
    for ax, (task, title) in zip(axes, TASK_NAMES.items(), strict=True):
        for model in MAIN_MODELS:
            g = p.filter(pl.col("task") == task, pl.col("model") == model).sort("x")
            if g.height:
                ax.plot(g["x"], g["lift"], marker="o", ms=3, label=MODEL_NAMES[model])
        ax.axhline(0, ls="--", lw=0.8, color="0.4")
        ax.set_title(title)
        ax.set_xticks(range(-5, 0), [f"{j}" for j in range(-5, 0)])
        ax.set_xlabel("token before the answer")
    axes[0].set_ylabel("score above chance")
    fullest = max(axes, key=lambda a: len(a.get_lines()))
    fig.legend(*fullest.get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=9,
               frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(root / "analysis" / f"fig_positions.{ext}", dpi=200)
    plt.close(fig)


def paper_tables(root: Path) -> None:
    """Table 1 (end of the template against the other parts before the answer), the rules of
    prior work, and the agreement of the readers, as CSV and markdown."""
    import polars as pl

    from nla_token_selector.analysis import BEFORE

    pr = pl.read_csv(root / "analysis" / "paired.csv").filter(pl.col("reader") != "linear model")
    pr = pr.with_columns(alt=pl.col("b").str.split("@").list.first(),
                         k=pl.col("a").str.split("@").list.last())
    parts = (pr.filter(pl.col("alt").is_in(list(BEFORE)))
             .group_by("model", "task", "reader", "k")
             .agg((pl.col("lo") > 0).all().alias("first"), (pl.col("hi") < 0).any().alias("beaten"))
             .with_columns(outcome=pl.when("first").then(pl.lit("significantly first"))
                           .when("beaten").then(pl.lit("significantly beaten"))
                           .otherwise(pl.lit("tie"))))
    table1 = (parts.group_by("task", "reader", "k", "outcome").len()
              .pivot(on="outcome", index=["task", "reader", "k"], values="len").fill_null(0)
              .sort("k", "task", "reader"))
    rules = (pr.filter(~pl.col("alt").is_in(list(BEFORE)))
             .group_by("task", "b").agg(pl.col("diff").mean().round(3).alias("mean lead"),
                                         (pl.col("lo") > 0).sum().alias("end of template better"),
                                         (pl.col("hi") < 0).sum().alias("rule better"),
                                         pl.len().alias("cells"))
             .sort("task", "b"))
    agree = (pl.read_csv(root / "analysis" / "agreement.csv").group_by("task", "k")
             .agg(pl.col("W").mean().round(2).alias("mean W"),
                  pl.col("W").min().round(2).alias("min W"))
             .sort("k", "task"))
    for name, t in (("table_parts", table1), ("table_rules", rules), ("table_agreement", agree)):
        t.write_csv(root / "analysis" / f"{name}.csv")
        with pl.Config(tbl_formatting="MARKDOWN", tbl_hide_column_data_types=True,
                       tbl_hide_dataframe_shape=True, tbl_rows=-1, tbl_cols=-1,
                       fmt_str_lengths=60, tbl_width_chars=300):
            (root / "analysis" / f"{name}.md").write_text(str(t) + "\n")


def figures(root: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    figure_parts(root)
    figure_positions(root)
    paper_tables(root)


def analyze(root: Path, workers: int) -> None:
    """All analyses for every model with saved values; one CSV per analysis under root/analysis.
    The paired comparisons run on `workers` processes."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    import polars as pl

    registry = benchmarks.registry(benchmarks.load_inputs(DATA))
    questions = {n: b.question for n, b in registry.items()}
    outs = [outputs_of(root, m) for m in MAIN_MODELS if (root / m / "values.parquet").exists()]
    # spawn: Polars, which the comparisons use, can deadlock in a forked child
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        tables = {"paired": [r for o in outs for r in paired_rows(o, questions, pool)],
                  "positions": [r for o in outs for r in position_rows(o, questions, pool)],
                  "quirks": [r for o in outs for r in quirk_rows(o)],
                  "splits": [r for o in outs for r in split_rows(o, questions)],
                  "agreement": [r for o in outs for r in agreement_rows(root, o.model)]}
    (root / "analysis").mkdir(exist_ok=True)
    for name, rows in tables.items():
        pl.DataFrame(rows).write_csv(root / "analysis" / f"{name}.csv")
        print(name, len(rows), "rows", flush=True)
    figures(root)


def fetch(no_activations: bool) -> None:
    from huggingface_hub import snapshot_download

    ignore = ["**/activations.parquet"] if no_activations else None
    print(snapshot_download(PILOTS_DATASET, repo_type="dataset", local_dir=".",
                            ignore_patterns=ignore))


STAGES = {"build": build, "answer": answer, "label": label, "extract": extract,
          "explain": explain, "warm": warm, "read": score}


def make_run(args: argparse.Namespace, env: dict[str, str]) -> Run:
    registry = benchmarks.registry(benchmarks.load_inputs(DATA))
    visible = env.get("CUDA_VISIBLE_DEVICES", "0")
    names = args.readers.split(",")
    setup = Setup({name: b.question for name, b in registry.items()},
                  tuple(r.model for r in READERS if r.name in names), Api.from_env(env))
    return Run(args.model, Paths.from_env(env), registry, setup,
               len(visible.split(",")) if visible else 1,
               Shard(*(int(x) for x in args.shard.split("/"))), Path(args.root), args.limit,
               args.workers)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=[*STAGES, "inputs", "quirks", "analyze", "prefetch", "fetch"])
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--shard", default="0/1", help="i/n: explain shard i of n")
    ap.add_argument("--readers", default="", help="comma list of reader names (llm.READERS)")
    ap.add_argument("--no-activations", action="store_true", help="fetch without activations")
    ap.add_argument("--root", default="main", help="output folder (main; another for smoke runs)")
    ap.add_argument("--limit", type=int, help="build: first N transcripts of each benchmark")
    ap.add_argument("--workers", type=int, default=1, help="read: processes that score the jobs")
    args = ap.parse_args()
    if args.stage == "inputs":
        return inputs()
    if args.stage == "quirks":
        return quirks()
    if args.stage == "analyze":
        return analyze(Path(args.root), args.workers)
    if args.stage == "prefetch":
        return prefetch(benchmarks.registry(benchmarks.load_inputs(DATA)))
    if args.stage == "fetch":
        return fetch(args.no_activations)
    run = make_run(args, dict(os.environ))
    run.dir.mkdir(parents=True, exist_ok=True)
    STAGES[args.stage](run)


if __name__ == "__main__":
    main()
