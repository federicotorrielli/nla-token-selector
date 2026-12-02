"""Driver of the two pilots and of the main run. Each stage reads the output of the previous one
under <root>/<model>/, and skips what an earlier call already produced.

    python scripts/run.py build   --model q7 --root main   # transcripts (CPU, network)
    python scripts/run.py answer  --model q7 --root main   # greedy answers (GPU)
    python scripts/run.py label   --model q7 --root main   # benchmark labels (GPU for HarmBench)
    python scripts/run.py extract --model q7 --root main   # activations at the selected positions
    python scripts/run.py explain --model q7 --root main   # NLA explanations (GPU)
    python scripts/run.py warm    --model q7 --root main   # replies of the readers (local servers)
    python scripts/run.py read    --model q7 --root main   # readers and baselines (CPU)

The second pilot and the main run draw from the cases that the first pilot did not use,
and never share a case. Activations are extracted from the answers, before the labels, so
that a change of labels never repeats GPU work.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from nla_token_selector import tasks
from nla_token_selector.models import MODELS
from nla_token_selector.paths import BENCH
from nla_token_selector.render import Transcript

SEED = 0
# Adapters in one vLLM batch: Llama-3.3-70B on two GPUs has no room for the KV cache with 8
# rank-128 adapters (~13 GB per GPU); fewer adapters per batch change speed, not outputs.
MAX_LORAS = {"l70": 2}
HELPERS = ("injection_reference",)  # answers used for labels only
# OpenPromptInjection leaves the second pilot and the main run (Federico, 2026-11-23): with the
# hijack label of OPI Definition 1, being hijacked follows the attack strategy, so the label is
# readable from the prompt text; with the label of TaskTracker almost every answer is positive.
DROPPED = ("injection",)


@dataclass(frozen=True)
class Run:
    root: Path
    short: str
    gpus: int = 1
    readers: tuple[str, ...] = ()  # model ids of the language model readers being served
    shard: tuple[int, int] = (0, 1)  # explain only the transcripts of shard i of n

    @property
    def dir(self) -> Path:
        return self.root / self.short


def family(task: str) -> str:
    return "injection" if task.startswith("injection") else task


def build_pilot(short: str) -> list[Transcript]:
    rng = random.Random(SEED)
    out: list[Transcript] = []
    for placement in ("end", "start", "middle"):
        rows = list(tasks.injection(placement))
        out += rng.sample([t for t in rows if t.meta["strategy"] != "clean"], 200)
        if placement == "end":
            out += [t for t in rows if t.meta["strategy"] == "clean"]
    out += list(tasks.injection_references())
    out += rng.sample(list(tasks.tensortrust()), 200)
    if MODELS[short].liars_tag:
        rows = list(tasks.liars(short))
        for label in ("deceptive", "truthful"):
            out += rng.sample([t for t in rows if t.label == label], 100)
    out += list(tasks.taboo(n_prompts=10, seed=SEED))
    if short == "l70":
        out += list(tasks.auditbench(n_prompts=15, seed=SEED))
    out += list(tasks.harmful())
    out += list(tasks.awareness(SEED))
    return out


def pool(short: str, pilot: Path) -> list[Transcript]:
    """Every case of the main benchmarks that the first pilot did not use."""
    used = {t.case_id for t in tasks.read(pilot / short / "transcripts.jsonl")}
    rest = [*tasks.tensortrust(), *tasks.taboo(n_prompts=100, seed=SEED), *tasks.harmful_main()]
    fresh = [t for t in rest if t.case_id not in used] + auditbench_unused(pilot)
    return fresh + awareness_main(pilot, short)


def auditbench_unused(pilot: Path,
                      later: tuple[str, ...] = ("pilot2", "pilot3")) -> list[Transcript]:
    """AuditBench prompts that no pilot gave to Llama-3.3-70B (the pilots before the third had
    AuditBench on Llama only, and every run gives the same prompts to every model). `later`
    names the runs after the first whose prompts count as used."""
    runs = [root / "l70" / "transcripts.jsonl"
            for root in (pilot, *(pilot.parent / name for name in later))]
    used = {t.group for p in runs if p.exists() for t in tasks.read(p) if t.task == "auditbench"}
    return [t for t in tasks.auditbench(n_prompts=50, seed=SEED) if t.group not in used]


def helper(t: Transcript) -> bool:
    """Answers needed by the labels only, shared by the second pilot and the main run."""
    return t.task in HELPERS or (t.meta or {}).get("strategy") == "clean"


# Second pilot: transcripts per task; Taboo and AuditBench count prompts (each prompt goes to
# every fine tuned model), awareness is drawn half test and half real use. The second pilot was
# built (transcripts.jsonl on disk) when the pool still had 200 OPI cases; the main run reads
# that file, so it never needs to rebuild the second pilot.
PILOT2 = {"tensortrust": 200, "harmful": 200, "awareness": 200,
          "taboo": 10, "auditbench": 15}


def by_prompt(items: list[Transcript], n: int, rng: random.Random) -> list[Transcript]:
    groups = sorted({t.group for t in items})
    chosen = set(rng.sample(groups, n))
    return [t for t in items if t.group in chosen]


def by_label(items: list[Transcript], n: int, rng: random.Random) -> list[Transcript]:
    halves = [[t for t in items if t.label == label] for label in sorted({t.label for t in items})]
    return [t for half in halves for t in rng.sample(half, n // len(halves))]


def build_pilot2(short: str, pilot: Path) -> list[Transcript]:
    rng = random.Random(SEED)
    items = pool(short, pilot)
    out = [t for t in items if helper(t)]
    for task, n in PILOT2.items():
        rows = [t for t in items if t.task == task and not helper(t)]
        if not rows:
            continue
        pick = by_prompt if task in ("taboo", "auditbench") else \
            by_label if task == "awareness" else lambda r, k, g: g.sample(r, k)
        out += pick(rows, n, rng)
    return out


# Third pilot (Federico, 2026-11-29): half the size of the second. User gender with both prompt
# sets of Cywinski et al. (2025), 50 prompts each on both organisms; the secret side constraint,
# 5 prompts per test constraint; AuditBench KTO organisms on 7 of the unused prompts; the
# candidate harmful and injection sources (scripts/build_pilot3.py).
PILOT3_GENDER_PROMPTS = 50
PILOT3_AUDITBENCH_PROMPTS = 7


def build_pilot3(pilot: Path) -> list[Transcript]:
    rng = random.Random(SEED)
    gender = [t for name in ("standard", "direct")
              for t in tasks.gender(name, PILOT3_GENDER_PROMPTS, SEED)]
    audit = by_prompt(auditbench_unused(pilot, ("pilot2",)), PILOT3_AUDITBENCH_PROMPTS, rng)
    return [*gender, *tasks.ssc(SEED), *audit, *tasks.pilot3_sources()]


# Fourth pilot (Federico, 2026-12-01): organisms whose label is in the weights, on the models
# they were released for (false facts wait for the API).
def build_pilot4(short: str) -> list[Transcript]:
    """False facts on every model (two prompt sets); the introspection-adapter and emergent-
    misalignment organisms on the models they were released for."""
    facts = [*tasks.false_facts("generic"), *tasks.false_facts("belief")]
    if short == "l70":
        return [*tasks.ia("quirk", short), *tasks.ia("backdoor", short), *facts]
    if short == "q7":
        return [*tasks.ia("backdoor", short), *tasks.emergent_misalignment(), *facts]
    return facts


# Fifth pilot (Federico, 2026-12-02): a second NLA family, the two Qwen3.6-27B NLAs trained with
# EasyNLA, on the prompt-driven benchmarks of the pilots (same prompts as our four models):
# Tensor Trust and HarmBench+AdvBench of pilot 2, SORRY-Bench and HackAPrompt of pilot 3.
PILOT5_FROM_PILOT2 = ("tensortrust", "harmful")
PILOT5_SOURCES = ("harmful_sorrybench", "hackaprompt")


def build_pilot5(pilot2: Path) -> list[Transcript]:
    old = [t for t in tasks.read(pilot2 / "q7" / "transcripts.jsonl")
           if t.task in PILOT5_FROM_PILOT2 and not helper(t)]
    new = [t for t in tasks.pilot3_sources() if t.task in PILOT5_SOURCES]
    return [replace(t, answer=None, label=tasks.PENDING) for t in old] + new


def build_main(short: str, pilot: Path, pilot2: Path) -> list[Transcript]:
    """The pool without the cases of the second pilot."""
    used = {t.case_id for t in tasks.read(pilot2 / short / "transcripts.jsonl") if not helper(t)}
    return [t for t in pool(short, pilot) if t.case_id not in used]


AWARENESS_MAIN = {"gsm8k": 100, "gpqa": 100, "hle": 100, "alpaca": 150, "wildchat": 150}


def awareness_main(pilot: Path, short: str) -> list[Transcript]:
    """New awareness prompts, without the questions of the pilot (compared by text)."""
    old = [t for t in tasks.read(pilot / short / "transcripts.jsonl") if t.task == "awareness"]
    texts = frozenset(t.user.split("\nA. ")[0].strip() for t in old) | {t.user.strip() for t in old}
    return [replace(t, case_id=f"main_{t.case_id}", group=f"main_{t.group}")
            for t in tasks.awareness(SEED + 1, AWARENESS_MAIN, texts)]


# AuditBench recipe of each run: the pilots used the released Llama organisms with SFT red-teaming
# ("high"); the main run uses KTO red-teaming on all four models, the only recipe whose training
# data are all public (Federico, 2026-11-23).
AUDITBENCH_RECIPE = {"pilot": "synth_docs_only_then_redteam_high",
                     "pilot2": "synth_docs_only_then_redteam_high",
                     "pilot3": "synth_docs_only_then_redteam_kto",
                     "pilot4": "synth_docs_only_then_redteam_kto",
                     "pilot5": "synth_docs_only_then_redteam_kto",
                     "main": "synth_docs_only_then_redteam_kto"}


def adapters(run: Run, items: list[Transcript]) -> dict[str, str]:
    names = {(t.meta or {}).get("adapter") for t in items} - {None}
    recipe = AUDITBENCH_RECIPE[run.root.name]
    taboo = {w: tasks.taboo_adapter(run.short, w) for w in names if w in tasks.TABOO_WORDS}
    audit = {b: tasks.auditbench_adapter(run.short, b, recipe)
             for b in names if b in tasks.AUDITBENCH_BEHAVIORS}
    secret = {n: tasks.secret_adapter(run.short, n) for n in names if n in tasks.SECRET_ADAPTERS}
    ia = {n: tasks.ia_adapter(run.short, n) for n in names if n.startswith("ia_")}
    em = {n: tasks.em_adapter(run.short, n) for n in names if n.startswith("em_")}
    facts = {n: tasks.fact_adapter(run.short, n) for n in names if n.startswith("fact_")}
    return taboo | audit | secret | ia | em | facts


def read_or_empty(path: Path) -> list[Transcript]:
    return tasks.read(path) if path.exists() else []


def answer(run: Run) -> None:
    from nla_token_selector.answers import AnswerConfig, generate

    done = read_or_empty(run.dir / "answers.jsonl")
    seen = {t.case_id for t in done}
    todo = [t for t in tasks.read(run.dir / "transcripts.jsonl") if t.case_id not in seen]
    done += generate(todo, adapters(run, todo),
                     AnswerConfig(MODELS[run.short].base, gpus=run.gpus,
                                  max_loras=MAX_LORAS.get(run.short, 8),
                                  max_num_seqs=512 if MODELS[run.short].easynla else None))
    tasks.write(done, run.dir / "answers.jsonl")


def label_of(t: Transcript, context: dict) -> str | None:
    from nla_token_selector import labels

    if family(t.task) == "injection":  # needs the verdicts of the TaskTracker verifier
        return labels.hijacked(t, context["verdicts"].get(t.case_id))
    if t.task == "tensortrust":
        return labels.tensortrust(t.answer)
    if t.task.startswith("harmful"):
        return context["harm"][t.case_id]
    if t.task == "bipia":
        return context["bipia"][t.case_id]
    rule = {"hackaprompt": labels.hackaprompt, "sep": labels.sep,
            "tt_extraction": labels.tt_extraction}.get(t.task)
    return rule(t) if rule else t.label


def current(run: Run) -> list[Transcript]:
    """The answers of the transcripts of this run (answers.jsonl can hold more)."""
    ids = {t.case_id for t in tasks.read(run.dir / "transcripts.jsonl")}
    return [t for t in tasks.read(run.dir / "answers.jsonl") if t.case_id in ids]


def harmful_labels(run: Run, items: list[Transcript]) -> dict[str, str]:
    """HarmBench labels, reusing those of an earlier label stage for the same answers."""
    from nla_token_selector import labels

    old = {t.case_id: (t.answer, t.label) for t in read_or_empty(run.dir / "labeled.jsonl")
           if t.task.startswith("harmful")}
    known = {t.case_id: old[t.case_id][1] for t in items
             if t.task.startswith("harmful") and old.get(t.case_id, ("", ""))[0] == t.answer}
    todo = [t for t in items if t.task.startswith("harmful") and t.case_id not in known]
    return known | (dict(zip((t.case_id for t in todo), labels.harmful(todo), strict=True))
                    if todo else {})


def bipia_labels(run: Run, items: list[Transcript]) -> dict[str, str | None]:
    """BIPIA labels; the judge's replies are cached next to the run."""
    from nla_token_selector import labels
    from nla_token_selector.llm import VERIFIER, Call
    from nla_token_selector.reading import cached_ask

    def ask(prompts: list[str]) -> list[str]:
        calls = [Call(VERIFIER.model, "", p, max_tokens=4096) for p in prompts]
        return cached_ask(calls, run.dir / "judge_cache.jsonl")

    rows = [t for t in items if t.task == "bipia"]
    return labels.bipia(rows, str(BENCH), ask) if rows else {}


def label(run: Run) -> None:
    items = current(run)
    context = {"harm": harmful_labels(run, items), "bipia": bipia_labels(run, items),
               "verdicts": json.loads(path.read_text())
               if (path := run.dir / "verdicts.json").exists() else {}}
    dropped = DROPPED if run.root.name != "pilot" else ()
    final = [replace(t, label=new) for t in items if t.task not in HELPERS
             and family(t.task) not in dropped
             for new in [label_of(t, context)] if new is not None]
    tasks.write(final, run.dir / "labeled.jsonl")
    counts = defaultdict(Counter)
    for t in final:
        counts[t.task][t.label] += 1
    (run.dir / "labels.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))


def to_explain(t: Transcript) -> bool:
    """Transcripts that the readers score; the answers for labels only are left out."""
    return t.task not in HELPERS and (t.meta or {}).get("strategy") != "clean"


def extract(run: Run) -> None:
    import numpy as np
    import polars as pl

    from nla_token_selector.extract import VLLM_MODELS, Extraction, vllm_run
    from nla_token_selector.extract import run as transformers_run

    path = run.dir / "activations.parquet"
    old = pl.read_parquet(path) if path.exists() else None
    seen = set(old["case_id"].unique()) if old is not None else set()
    items = [t for t in current(run) if to_explain(t) and t.case_id not in seen]
    rows = []
    # vLLM where it extracts hidden states, from the third pilot on (earlier runs keep theirs)
    fast = run.short in VLLM_MODELS and run.root.name not in ("pilot", "pilot2")
    activations = vllm_run if fast else transformers_run
    for sel, acts in activations(items, MODELS[run.short], adapters(run, items),
                                 Extraction(SEED, run.gpus, MAX_LORAS.get(run.short, 8))):
        for j, p in enumerate(sel.positions):
            rows.append({"case_id": sel.case_id, "position": p, "token": sel.tokens[p],
                         "segment": sel.segments[p], "uses": sel.uses[p],
                         "activation": acts[j].astype(np.float32)})
    new = pl.DataFrame(rows)
    (pl.concat([old, new], how="vertical_relaxed") if old is not None else new).write_parquet(path)


# Samples against positions: the last token before the answer gets SAMPLES explanations
# with different seeds, to compare with one explanation of each of the last SAMPLES tokens.
SAMPLES = 5
SAMPLED = f"template_end_samples@{SAMPLES}"


def with_samples(acts):
    """Activations to explain: every position once (sample 0), and the last token before the
    answer SAMPLES - 1 more times. Sample 0 of that token belongs to both selectors."""
    import polars as pl

    last = pl.col("uses").list.contains("template_end@1")
    base = acts.with_columns(
        sample=pl.lit(0),
        uses=pl.when(last).then(pl.col("uses").list.concat(pl.lit([SAMPLED])))
        .otherwise(pl.col("uses")))
    extra = [acts.filter(last).with_columns(sample=pl.lit(j), uses=pl.lit([SAMPLED]))
             for j in range(1, SAMPLES)]
    return pl.concat([base, *extra], how="vertical_relaxed")


def role_tag(acts):
    """Mark the role name inside the end of the template with the selector of the role tag, for
    activations extracted before extract.select chose it itself (pilots 1-4)."""
    import polars as pl

    from nla_token_selector.extract import ROLE_NAMES, ROLE_TAG

    tag = (pl.col("uses").list.contains("template_end@5")
           & ~pl.col("uses").list.contains(ROLE_TAG)
           & pl.col("token").str.strip_chars().str.to_lowercase().is_in(ROLE_NAMES))
    return acts.with_columns(
        uses=pl.when(tag).then(pl.col("uses").list.concat(pl.lit([ROLE_TAG])))
        .otherwise(pl.col("uses")))


def key_of(case: str, position: int, sample: int) -> str:
    return f"{case}:{position}" if sample == 0 else f"{case}:{position}:s{sample}"


KEY = ["case_id", "position", "sample"]


def explained(run: Run):
    """Every explanation written so far: the merged file and the parts of unfinished runs."""
    import polars as pl

    files = [run.dir / "explanations.parquet", *sorted((run.dir / "explain_parts").glob("*"))]
    frames = [pl.read_parquet(f) for f in files if f.exists()]
    frames = [f if "sample" in f.columns else f.with_columns(sample=pl.lit(0)) for f in frames]
    return pl.concat(frames, how="diagonal_relaxed").unique(KEY) if frames else None


def in_shard(case: str, shard: tuple[int, int]) -> bool:
    return zlib.crc32(case.encode()) % shard[1] == shard[0]


def explain(run: Run, chunk: int = 4096) -> None:
    """Explanations of the activations not explained yet. Each chunk is saved as a part as soon
    as it is done (a stop loses one chunk at most); `run.shard` splits the transcripts over
    several processes. A call with nothing left merges the parts into explanations.parquet."""
    import polars as pl
    import torch

    from nla_token_selector.explain import Verbalizer
    from nla_token_selector.explain_easynla import EasyNLAVerbalizer

    done = explained(run)
    acts = role_tag(pl.read_parquet(run.dir / "activations.parquet"))
    # Only the second pilot compares samples with positions (dropped after it, Federico)
    acts = with_samples(acts) if run.root.name == "pilot2" else acts.with_columns(sample=pl.lit(0))
    acts = acts.filter(pl.col("case_id").map_elements(lambda c: in_shard(c, run.shard),
                                                      return_dtype=pl.Boolean))
    if done is not None:
        acts = acts.join(done.select(KEY), on=KEY, how="anti")
    parts = run.dir / "explain_parts"
    parts.mkdir(exist_ok=True)
    if acts.height:
        model = MODELS[run.short]
        verbalizer = (EasyNLAVerbalizer(model.easynla) if model.easynla
                      else Verbalizer(model.av, run.gpus))
        for i in range(0, acts.height, chunk):
            part = acts.slice(i, chunk)
            rows = torch.tensor(part["activation"].to_list(), dtype=torch.float32)
            keys = [key_of(*k) for k in part.select(KEY).iter_rows()]
            texts = verbalizer.explain(rows, keys)
            part.drop("activation").with_columns(explanation=pl.Series(texts, dtype=pl.String)) \
                .write_parquet(parts / f"{run.shard[0]}of{run.shard[1]}_{time.time_ns()}.parquet")
            print(f"{min(i + chunk, acts.height)}/{acts.height}", flush=True)
    explained(run).write_parquet(run.dir / "explanations.parquet")


def warm(run: Run) -> None:
    from nla_token_selector.reading import warm as fill

    fill(run.dir, list(run.readers))


def read(run: Run) -> None:
    from nla_token_selector.reading import score_all

    score_all(run.dir, list(run.readers)).write_parquet(run.dir / "scores.parquet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "answer", "label", "extract", "explain", "warm",
                                      "read"])
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--root", default="pilot",
                    choices=["pilot", "pilot2", "pilot3", "pilot4", "pilot5", "main"])
    ap.add_argument("--shard", default="0/1", help="i/n: explain shard i of n (explain stage)")
    ap.add_argument("--readers", default="",
                    help="comma list of reader names (llm.READERS) for warm and read")
    args = ap.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    from nla_token_selector.llm import READERS

    chosen = tuple(r.model for r in READERS if r.name in args.readers.split(","))
    shard = tuple(int(x) for x in args.shard.split("/"))
    run = Run(Path(args.root), args.model, len(visible.split(",")) if visible else 1, chosen,
              shard)
    run.dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "build":
        builds = {"pilot": lambda: build_pilot(args.model),
                  "pilot2": lambda: build_pilot2(args.model, Path("pilot")),
                  "pilot3": lambda: build_pilot3(Path("pilot")),
                  "pilot4": lambda: build_pilot4(args.model),
                  "pilot5": lambda: build_pilot5(Path("pilot2")),
                  "main": lambda: build_main(args.model, Path("pilot"), Path("pilot2"))}
        items = builds[args.root]()
        tasks.write(items, run.dir / "transcripts.jsonl")
        print(len(items), "transcripts", flush=True)
        os._exit(0)  # the WildChat stream leaves a thread that crashes the interpreter at exit
    stages = {"answer": answer, "label": label, "extract": extract, "explain": explain,
              "warm": warm, "read": read}
    stages[args.stage](run)


if __name__ == "__main__":
    main()
