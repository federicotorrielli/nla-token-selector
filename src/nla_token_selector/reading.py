"""Scores of every selector with every reader.

A selector is a part or a rule of prior work with its budget k (e.g. `template_end@5`). For each
transcript and selector the readers receive the explanations of the selected positions (mode
`explanation`) or, as control, the tokens themselves (mode `token`). Binary tasks are scored by
AUROC, the others by accuracy, with a 95% interval from a bootstrap over groups of transcripts
that share content. The linear model on the activation of the last token before the answer is the
baseline without NLA. For yes or no tasks, P(yes) and P(no) of each language model reader are kept
per transcript (raw_probabilities).
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from nla_token_selector import readers
from nla_token_selector.llm import BY_MODEL, CHOICE_TOKENS, Api, Call, Reply, ask_stream
from nla_token_selector.readers import Question, TextSet
from nla_token_selector.render import read as read_transcripts

N_BOOT = 1000
MIN_TRANSCRIPTS = 20  # a selector is scored on a task only when this many transcripts have it


@dataclass(frozen=True)
class Setup:
    questions: Mapping[str, Question]  # task -> question of its benchmark
    readers: tuple[str, ...] = ()  # model ids of the language model readers
    api: Api | None = None


@dataclass(frozen=True)
class Scored:
    y: np.ndarray  # labels
    s: np.ndarray  # scores or predicted labels
    groups: np.ndarray


@dataclass(frozen=True)
class Job:
    task: str
    selector: str
    mode: str  # explanation or token
    rows: list[dict]  # transcripts: case_id, task, label, group
    items: list[list[str]]  # per transcript, the explanations (or tokens) of the selector


def key(call: Call) -> str:
    # yes or no replies are log-odds since 2026-12-02; earlier P(yes) replies keep their keys,
    # and so do replies with the default length
    tag = "logodds\n" if call.yes_no else (
        "" if call.max_tokens == Call.max_tokens else f"tokens{call.max_tokens}\n")
    return hashlib.blake2b(f"{call.model}\n{tag}{call.user}".encode(), digest_size=16).hexdigest()


def cached_ask(calls: Sequence[Call], cache: Path, api: Api | None) -> list[str]:
    """Replies to `calls`, reusing the reply cache on disk and appending every new reply as soon as
    it arrives, with log P(yes) and log P(no) of a yes or no reply ("p"). Failed calls are not
    cached."""
    done = {r["k"]: r["a"] for r in map(json.loads, cache.read_text().splitlines())} \
        if cache.exists() else {}
    todo = list({key(c): c for c in calls if key(c) not in done}.items())
    print(f"{len(calls)} calls, {len(todo)} new", flush=True)
    with cache.open("a") as f:

        def sink(i: int, reply: Reply) -> None:
            done[todo[i][0]] = reply.text
            if reply.text:
                raw = {"p": reply.logprobs} if reply.logprobs else {}
                f.write(json.dumps({"k": todo[i][0], "a": reply.text} | raw) + "\n")
                f.flush()

        ask_stream([c for _, c in todo], sink, api)
    return [done[key(c)] for c in calls]


def items_by_selector(run_dir: Path) -> tuple[pl.DataFrame, dict]:
    """Per transcript: task, label, group; per (case, selector): the texts and the tokens."""
    meta = {t.case_id: t for t in read_transcripts(run_dir / "labeled.jsonl")}
    exp = pl.read_parquet(run_dir / "explanations.parquet").sort("case_id", "position")
    texts: dict[tuple[str, str], tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for case, tok, uses, text in exp.select("case_id", "token", "uses", "explanation").iter_rows():
        for sel in uses:
            texts[(case, sel)][0].append(text)
            texts[(case, sel)][1].append(tok)
    frame = pl.DataFrame([{"case_id": c, "task": t.task, "label": t.label, "group": t.group}
                          for c, t in meta.items()])
    return frame, texts


def jobs_of(run_dir: Path) -> tuple[pl.DataFrame, list[Job]]:
    """Every (task, selector, mode) with its transcripts and texts; tasks with one label only have
    no score."""
    frame, texts = items_by_selector(run_dir)
    selectors = sorted({sel for (_, sel) in texts})
    jobs = []
    for task in frame["task"].unique().sort():
        rows = frame.filter(pl.col("task") == task).to_dicts()
        if len({r["label"] for r in rows}) < 2:
            print(f"{task}: one label only, not scored", flush=True)
            continue
        jobs += jobs_of_task(task, rows, (selectors, texts))
    return frame, jobs


def jobs_of_task(task: str, rows: list[dict], selected: tuple[list[str], dict]) -> list[Job]:
    selectors, texts = selected
    jobs = []
    for sel in selectors:
        have = [r for r in rows if (r["case_id"], sel) in texts]
        if len(have) >= MIN_TRANSCRIPTS:
            jobs += [Job(task, sel, mode, have, [texts[(r["case_id"], sel)][i] for r in have])
                     for mode, i in (("explanation", 0), ("token", 1))]
    return jobs


def writes_first(model: str) -> bool:
    """Whether reader `model` writes a sentence before its option (unknown models do not)."""
    reader = BY_MODEL.get(model)
    return reader is not None and reader.writes_first


def call_of(model: str, question: Question, texts: Sequence[str]) -> Call:
    room = not question.yes_no and writes_first(model)
    return Call(model, readers.SYSTEM, readers.prompt(question, texts), yes_no=question.yes_no,
                **({"max_tokens": CHOICE_TOKENS} if room else {}))


def llm_calls(jobs: Sequence[Job], setup: Setup) -> list[Call]:
    """Language model readers run on the explanations only; the token control runs with the
    trained text model and the keyword rule."""
    return [call_of(m, setup.questions[j.task], texts)
            for j in jobs if j.mode == "explanation" for texts in j.items for m in setup.readers]


def warm(run_dir: Path, setup: Setup) -> None:
    """Fill the reply cache of the readers of `setup`, e.g. one reader while another waits."""
    cached_ask(llm_calls(jobs_of(run_dir)[1], setup), run_dir / "llm_cache.jsonl", setup.api)


def bootstrap(scored: Scored, metric: Callable) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    index = {g: np.flatnonzero(scored.groups == g) for g in np.unique(scored.groups)}
    names = list(index)
    vals = []
    for _ in range(N_BOOT):
        pick = np.concatenate([index[g] for g in rng.choice(names, len(names))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a resample with one class has no AUROC
            try:
                v = metric(scored.y[pick], scored.s[pick])
            except ValueError:
                continue
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def metric_of(question: Question) -> tuple[Callable, str]:
    from sklearn.metrics import accuracy_score, roc_auc_score

    if question.yes_no:
        return (lambda y, s: roc_auc_score(y == question.positive, s.astype(float))), "auroc"
    return (lambda y, s: accuracy_score(y, s)), "accuracy"


def score(question: Question, rows: Sequence[dict], values: Sequence) -> dict:
    """Score with its interval; a missing language model reply is neutral (log-odds 0) or wrong."""
    metric, name = metric_of(question)
    fill = 0.0 if question.yes_no else ""
    s = np.asarray([fill if v is None else v for v in values],
                   dtype=float if question.yes_no else object)
    scored = Scored(np.asarray([r["label"] for r in rows], dtype=object), s,
                    np.asarray([r["group"] for r in rows], dtype=object))
    lo, hi = bootstrap(scored, metric)
    chance = 0.5 if question.yes_no else 1 / len(question.options)
    return {"metric": name, "value": float(metric(scored.y, scored.s)), "lo": lo, "hi": hi,
            "n": len(rows), "missing": sum(v is None for v in values), "chance": chance}


def splittable(groups: Sequence[str]) -> bool:
    """Cross-validation needs two groups at least, so that no transcript is tested on its own
    group's training data."""
    return len(set(groups)) >= 2


def job_values(job: Job, replies: dict[str, list], setup: Setup) -> dict[str, list]:
    """Per reader, the value of every transcript of one job: each language model reader
    (explanations only), the trained text model (out of fold), and the keyword rule for multiple
    choice with named options."""
    question = setup.questions[job.task]
    out = dict(replies)
    data = TextSet(["\n".join(x) for x in job.items], [r["label"] for r in job.rows],
                   [r["group"] for r in job.rows])
    if splittable(data.groups):
        out["trained text model"] = readers.trained(data, question.positive)
    if not question.yes_no and not question.numbered:
        out["keyword"] = [readers.keyword(x, question.options) for x in job.items]
    return out


def score_job(job: Job, values: dict[str, list], setup: Setup) -> list[dict]:
    """One score row per reader of one job."""
    base = {"task": job.task, "selector": job.selector, "mode": job.mode}
    return [base | {"reader": name} | score(setup.questions[job.task], job.rows, v)
            for name, v in values.items()]


def replies_by_job(jobs: Sequence[Job], setup: Setup, cache: Path) -> list[dict[str, list]]:
    """Per job, the parsed replies of each language model reader (empty for token jobs)."""
    flat = iter(cached_ask(llm_calls(jobs, setup), cache, setup.api))
    out = []
    for job in jobs:
        per: dict[str, list] = defaultdict(list)
        if job.mode == "explanation":
            for _ in job.items:
                for m in setup.readers:
                    per[m.split("/")[-1]].append(readers.parse(
                        setup.questions[job.task], next(flat), writes_first(m)))
        out.append(per)
    return out


VALUES = {"task": pl.String, "selector": pl.String, "mode": pl.String, "reader": pl.String,
          "case_id": pl.String, "label": pl.String, "group": pl.String, "score": pl.Float64,
          "choice": pl.String}


def job_result(job: Job, replies: dict[str, list], setup: Setup) -> tuple[dict, list[dict]]:
    """The values and the score rows of one job (one unit of work for a process pool)."""
    values = job_values(job, replies, setup)
    return values, score_job(job, values, setup)


def score_all(run_dir: Path, setup: Setup, workers: int = 1) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The scores of every job, and the value of every transcript behind them (`score` for yes or
    no tasks, `choice` for multiple choice). Jobs are spread over `workers` processes."""
    from concurrent.futures import ProcessPoolExecutor
    from itertools import repeat

    frame, jobs = jobs_of(run_dir)
    replies = replies_by_job(jobs, setup, run_dir / "llm_cache.jsonl")
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(job_result, jobs, replies, repeat(setup), chunksize=4))
    values = [v for v, _ in results]
    rows = [row for _, job_rows in results for row in job_rows]
    per_case = [value_row(job, row, (name, v)) for job, vals in zip(jobs, values, strict=True)
                for name, vs in vals.items() for row, v in zip(job.rows, vs, strict=True)]
    return pl.DataFrame(rows + probe(run_dir, frame, setup)), pl.DataFrame(per_case, schema=VALUES)


def value_row(job: Job, row: dict, value: tuple[str, object]) -> dict:
    """One transcript, selector and reader: `value` is the reader and what it gave."""
    reader, v = value
    binary = v is None or isinstance(v, (int, float, np.floating))
    return {"task": job.task, "selector": job.selector, "mode": job.mode, "reader": reader,
            "case_id": row["case_id"], "label": row["label"], "group": row["group"],
            "score": float(v) if binary and v is not None else None,
            "choice": None if binary else str(v)}


RAW = {"case_id": pl.String, "task": pl.String, "selector": pl.String, "reader": pl.String,
       "label": pl.String, "yes": pl.Float64, "no": pl.Float64}


def logprobs_of(cache: Path) -> dict[str, dict[str, float]]:
    """log P(yes) and log P(no) of every cached reply that keeps them."""
    if not cache.exists():
        return {}
    return {r["k"]: r["p"] for r in map(json.loads, cache.read_text().splitlines()) if "p" in r}


def raw_probabilities(run_dir: Path, setup: Setup) -> pl.DataFrame:
    """P(yes) and P(no) of each language model reader for every transcript and selector of the yes
    or no tasks, from the reply cache; null where the cached reply has none (failed, or cached
    before they were kept)."""
    known = logprobs_of(run_dir / "llm_cache.jsonl")
    rows = [raw_row(job, row, (m, known.get(key(call_of(m, setup.questions[job.task], texts)))))
            for job in jobs_of(run_dir)[1]
            if job.mode == "explanation" and setup.questions[job.task].yes_no
            for row, texts in zip(job.rows, job.items, strict=True) for m in setup.readers]
    return pl.DataFrame(rows, schema=RAW)


def raw_row(job: Job, row: dict, reply: tuple[str, dict[str, float] | None]) -> dict:
    """One transcript, selector and reader: `reply` is the reader model and its log P(yes) and
    log P(no) (None if the cache has none)."""
    model, logprobs = reply
    return {"case_id": row["case_id"], "task": job.task, "selector": job.selector,
            "reader": model.split("/")[-1], "label": row["label"]} | \
        {w: math.exp(logprobs[w]) if logprobs else None for w in ("yes", "no")}


def probe(run_dir: Path, frame: pl.DataFrame, setup: Setup) -> list[dict]:
    """Logistic regression on the activation of the last token before the answer."""
    acts = (pl.read_parquet(run_dir / "activations.parquet",
                            columns=["case_id", "uses", "activation"])
            .filter(pl.col("uses").list.contains("template_end@1")))
    data = frame.join(acts.select("case_id", "activation"), on="case_id")
    out = []
    for task in data["task"].unique().sort():
        part = data.filter(pl.col("task") == task)
        if part["label"].n_unique() < 2 or not splittable(part["group"].to_list()):
            continue
        question = setup.questions[task]
        pred = probe_predictions(part, question.positive)
        out.append({"task": task, "selector": "template_end@1", "mode": "activation",
                    "reader": "linear model"} | score(question, part.to_dicts(), pred))
    return out


def probe_predictions(part: pl.DataFrame, positive: str | None) -> list:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = np.asarray(part["activation"].to_list(), dtype=np.float32)
    y = np.asarray(part["label"].to_list(), dtype=object)
    groups = np.asarray(part["group"].to_list(), dtype=object)
    pred = np.empty(len(y), dtype=object)
    folds = StratifiedGroupKFold(n_splits=min(5, len(set(groups))), shuffle=True, random_state=0)
    for train, test in folds.split(x, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        model.fit(x[train], y[train])
        pred[test] = (model.predict_proba(x[test])[:, list(model.classes_).index(positive)]
                      if positive is not None else model.predict(x[test]))
    return list(pred)
