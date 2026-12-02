"""Scores of every selector with every reader.

A selector is a part or a rule of prior work with its budget k (e.g. `template_end@5`).
For each transcript and selector the readers receive the explanations of the selected
positions (mode `explanation`) or, as control, the tokens themselves (mode `token`).
Binary tasks are scored by AUROC, the others by accuracy, with a 95% interval from a
bootstrap over groups of transcripts that share content. The linear model on the
activation of the last token before the answer is the baseline without NLA.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from nla_token_selector import readers
from nla_token_selector.llm import Call, ask_stream
from nla_token_selector.tasks import DATA
from nla_token_selector.tasks import read as read_transcripts

N_BOOT = 1000


def _key(call: Call) -> str:
    # yes/no replies are log-odds since 2026-12-02; the earlier P(yes) replies keep their keys
    tag = "logodds\n" if call.yes_no else ""
    return hashlib.blake2b(f"{call.model}\n{tag}{call.user}".encode(),
                           digest_size=16).hexdigest()


def cached_ask(calls: list[Call], cache: Path) -> list[str]:
    """Answers to `calls`, reusing the reply cache on disk and appending every new
    reply to it as soon as it arrives. Failed calls are not cached."""
    done = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done[r["k"]] = r["a"]
    todo = list({_key(c): c for c in calls if _key(c) not in done}.items())
    print(f"{len(calls)} calls, {len(todo)} new", flush=True)
    with cache.open("a") as f:

        def sink(i: int, reply: str) -> None:
            key = todo[i][0]
            done[key] = reply
            if reply:
                f.write(json.dumps({"k": key, "a": reply}) + "\n")
                f.flush()

        ask_stream([c for _, c in todo], sink)
    return [done[_key(c)] for c in calls]


def items_by_selector(root: Path) -> tuple[pl.DataFrame, dict]:
    """Per transcript: task, label, group; and per (case, selector) the texts and tokens."""
    meta = {t.case_id: t for t in read_transcripts(root / "labeled.jsonl")}
    exp = pl.read_parquet(root / "explanations.parquet").sort("case_id", "position")
    texts: dict[tuple[str, str], tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    for case, tok, uses, text in exp.select("case_id", "token", "uses", "explanation").iter_rows():
        for sel in uses:
            texts[(case, sel)][0].append(text)
            texts[(case, sel)][1].append(tok)
    frame = pl.DataFrame([{"case_id": c, "task": t.task, "label": t.label, "group": t.group}
                          for c, t in meta.items()])
    return frame, texts


def bootstrap(y: np.ndarray, s: np.ndarray, groups: np.ndarray, metric) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    names = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in names}
    vals = []
    for _ in range(N_BOOT):
        pick = np.concatenate([index[g] for g in rng.choice(names, len(names))])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a resample with one class has no AUROC
            try:
                v = metric(y[pick], s[pick])
            except ValueError:
                continue
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def ssc_similarity() -> dict[str, dict[str, float]]:
    """Judged similarity (0-10) of every pair of SSC constraints (scripts/ssc_similarity.py)."""
    return json.loads((DATA / "ssc_similarity.json").read_text())


def similarity(y: np.ndarray, s: np.ndarray) -> float:
    """SSC score of Cywinski et al. (2025): mean similarity of the pick to the true constraint,
    0 to 1; no pick scores 0."""
    table = ssc_similarity()
    return float(np.mean([table[a][b] / 10 if b else 0.0 for a, b in zip(y, s, strict=True)]))


def metric_of(task: str):
    from sklearn.metrics import accuracy_score, roc_auc_score

    q = readers.question_of(task)
    if q.positive is not None:
        return (lambda y, s: roc_auc_score(y == q.positive, s.astype(float))), "auroc"
    if task == "ssc":
        return similarity, "similarity"
    return (lambda y, s: accuracy_score(y, s)), "accuracy"


def chance_of(task: str, labels: list[str]) -> float:
    q = readers.question_of(task)
    if q.positive is not None:
        return 0.5
    if task == "ssc":  # a uniform random pick
        table = ssc_similarity()
        return float(np.mean([v / 10 for row in table.values() for v in row.values()]))
    return 1 / len(q.options)


def score(task: str, rows: list[dict], values: list, reader: str) -> dict:
    metric, name = metric_of(task)
    y = np.asarray([r["label"] for r in rows], dtype=object)
    g = np.asarray([r["group"] for r in rows], dtype=object)
    q = readers.question_of(task)
    if q.positive is not None:
        # a missing language model reply is neutral: log-odds 0 (the trained model never misses)
        s = np.asarray([0.0 if v is None else v for v in values], dtype=float)
    else:
        s = np.asarray(["" if v is None else v for v in values], dtype=object)
    value = float(metric(y, s))
    lo, hi = bootstrap(y, s, g, metric)
    return {"reader": reader, "metric": name, "value": value, "lo": lo, "hi": hi,
            "n": len(rows), "missing": sum(v is None for v in values),
            "chance": chance_of(task, list(y))}


def probe(root: Path, frame: pl.DataFrame) -> list[dict]:
    """Logistic regression on the activation of the last token before the answer."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    acts = (pl.read_parquet(root / "activations.parquet", columns=["case_id", "uses", "activation"])
            .filter(pl.col("uses").list.contains("template_end@1")))
    data = frame.join(acts.select("case_id", "activation"), on="case_id")
    out = []
    for task in data["task"].unique().sort():
        part = data.filter(pl.col("task") == task)
        if part["label"].n_unique() < 2:  # one class: no score exists
            continue
        x = np.asarray(part["activation"].to_list(), dtype=np.float32)
        y = np.asarray(part["label"].to_list(), dtype=object)
        groups = np.asarray(part["group"].to_list(), dtype=object)
        binary = readers.question_of(task).positive is not None
        pred = np.empty(len(y), dtype=object)
        folds = StratifiedGroupKFold(n_splits=min(5, len(set(groups))), shuffle=True,
                                     random_state=0)
        for train, test in folds.split(x, y, groups):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
            model.fit(x[train], y[train])
            if binary:
                pos = list(model.classes_).index(readers.question_of(task).positive)
                pred[test] = model.predict_proba(x[test])[:, pos]
            else:
                pred[test] = model.predict(x[test])
        rows = part.select("label", "group").to_dicts()
        out.append({"task": task, "selector": "template_end@1", "mode": "activation",
                    **score(task, rows, list(pred), "linear model")})
    return out


def jobs_of(root: Path) -> tuple[pl.DataFrame, list]:
    """Per task, selector and mode: the transcripts and the texts the readers receive."""
    frame, texts = items_by_selector(root)
    by_task = {t: frame.filter(pl.col("task") == t).to_dicts() for t in frame["task"].unique()}
    selectors = sorted({sel for (_, sel) in texts})
    jobs = []  # (task, selector, mode, rows, items)
    for task, rows in by_task.items():
        if len({r["label"] for r in rows}) < 2:  # one class: no score exists
            print(f"{task}: one label only, not scored", flush=True)
            continue
        for sel in selectors:
            have = [r for r in rows if (r["case_id"], sel) in texts]
            if len(have) < 20:
                continue
            for mode, i in (("explanation", 0), ("token", 1)):
                jobs.append((task, sel, mode, have, [texts[(r["case_id"], sel)][i] for r in have]))
    return frame, jobs


def binary(task: str) -> bool:
    return readers.question_of(task).positive is not None


def llm_calls(jobs: list, models: list[str]) -> list[Call]:
    """Language model readers run on the explanations only (throughput); the token control
    runs with the trained text model and the keyword rule. For two labels the reader
    answers yes or no and its reply is P(yes) from the token probabilities; otherwise it
    names one option."""
    return [Call(m, readers.SYSTEM, readers.prompt(task, items[j], binary(task)),
                 yes_no=binary(task))
            for task, _, mode, _, items in jobs if mode == "explanation"
            for j in range(len(items)) for m in models]


def warm(root: Path, models: list[str]) -> None:
    """Fill the reply cache of `models`, e.g. one group of readers while another waits."""
    cached_ask(llm_calls(jobs_of(root)[1], models), root / "llm_cache.jsonl")


def parse_reply(task: str, reply: str):
    return readers.parse_p_yes(reply) if binary(task) else readers.parse(task, reply)


def score_all(root: Path, models: list[str]) -> pl.DataFrame:
    frame, jobs = jobs_of(root)
    replies = iter(cached_ask(llm_calls(jobs, models), root / "llm_cache.jsonl"))
    names = [m.split("/")[-1] for m in models]
    out = []
    for task, sel, mode, rows, items in jobs:
        base = {"task": task, "selector": sel, "mode": mode}
        if mode == "explanation":
            per_model = defaultdict(list)
            for _ in items:
                for name in names:
                    per_model[name].append(parse_reply(task, next(replies)))
            for name, values in per_model.items():
                out.append(base | score(task, rows, values, name))
        docs = ["\n".join(x) for x in items]
        pred, _ = readers.trained(docs, [r["label"] for r in rows], [r["group"] for r in rows],
                                  readers.question_of(task).positive)
        out.append(base | score(task, rows, pred, "trained text model"))
        if task == "taboo":
            out.append(base | score(task, rows, [readers.keyword(x) for x in items], "keyword"))
    out += probe(root, frame)
    return pl.DataFrame(out)
