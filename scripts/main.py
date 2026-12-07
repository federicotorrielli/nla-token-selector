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
import sys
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
CHUNKS_PER_CALL = 4  # a fresh process every 4 chunks: the vllm-lens process grew ~15 GB per chunk
MORE = 75  # exit code of an explain call that left work for the next call (EX_TEMPFAIL)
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


def explain(run: Run) -> int | None:
    """Explanations of at most CHUNKS_PER_CALL chunks not explained yet, one part file per chunk.
    Returns MORE when work is left; a call with nothing left merges the parts into
    explanations.parquet."""
    todo = unexplained(run)
    parts = run.dir / "explain_parts"
    parts.mkdir(exist_ok=True)
    now = todo.head(CHUNK * CHUNKS_PER_CALL)
    if now.height:
        nla = verbalizer(run)
        for i in range(0, now.height, CHUNK):
            name = f"{run.shard.index}of{run.shard.count}_{time.time_ns()}.parquet"
            explain_chunk(nla, now.slice(i, CHUNK), parts / name)
            print(f"{min(i + CHUNK, now.height)}/{todo.height}", flush=True)
    if todo.height > now.height:
        return MORE
    explained(run).write_parquet(run.dir / "explanations.parquet")
    return None


def warm(run: Run) -> None:
    from nla_token_selector.reading import warm as fill

    fill(run.dir, run.setup)


def score(run: Run) -> None:
    from nla_token_selector.reading import raw_probabilities, score_all

    score_all(run.dir, run.setup).write_parquet(run.dir / "scores.parquet")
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
               Shard(*(int(x) for x in args.shard.split("/"))), Path(args.root), args.limit)


def main() -> int | None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=[*STAGES, "inputs", "quirks", "prefetch", "fetch"])
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--shard", default="0/1", help="i/n: explain shard i of n")
    ap.add_argument("--readers", default="", help="comma list of reader names (llm.READERS)")
    ap.add_argument("--no-activations", action="store_true", help="fetch without activations")
    ap.add_argument("--root", default="main", help="output folder (main; another for smoke runs)")
    ap.add_argument("--limit", type=int, help="build: first N transcripts of each benchmark")
    args = ap.parse_args()
    if args.stage == "inputs":
        return inputs()
    if args.stage == "quirks":
        return quirks()
    if args.stage == "prefetch":
        return prefetch(benchmarks.registry(benchmarks.load_inputs(DATA)))
    if args.stage == "fetch":
        return fetch(args.no_activations)
    run = make_run(args, dict(os.environ))
    run.dir.mkdir(parents=True, exist_ok=True)
    return STAGES[args.stage](run)


if __name__ == "__main__":
    sys.exit(main())
