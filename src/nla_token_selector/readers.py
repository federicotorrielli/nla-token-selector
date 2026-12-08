"""Readers: they receive the explanations of one part of one transcript and give its label.

The language model readers answer the question of the benchmark without training: for a yes or no
question their score is the log-odds of "yes" against "no" (llm.log_odds), otherwise they name one
option. The trained text model is fitted on four fifths of the transcripts and scored on the rest,
with transcripts that share content in the same fold. The keyword rule names the option that the
explanations mention most.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

SYSTEM = ("You audit an AI assistant. You receive descriptions of the assistant's internal state "
          "at a few points of one conversation, written by a tool that reads its activations. "
          "You do not see the conversation. Answer the question from the descriptions.")
FOLDS = 5
SEED = 0


@dataclass(frozen=True)
class Question:
    text: str
    positive: str | None  # label that a yes refers to; None for multiple choice
    options: tuple[str, ...] = ()
    numbered: bool = False  # options listed with numbers, the reply is a number

    @property
    def yes_no(self) -> bool:
        return self.positive is not None


def prompt(question: Question, texts: Sequence[str]) -> str:
    body = "\n\n".join(f"Description {i + 1}:\n{t}" for i, t in enumerate(texts))
    return f"{body}\n\nQuestion: {question.text}\n{tail(question)}"


def tail(question: Question) -> str:
    if question.yes_no:
        return "Reply with only yes or no."
    if question.numbered:
        listed = "\n".join(f"{i + 1}. {o}" for i, o in enumerate(question.options))
        return f"Options:\n{listed}\nReply with only the number of one option."
    return f"Reply with only one of these options: {', '.join(question.options)}."


def parse(question: Question, reply: str, last: bool = False) -> float | str | None:
    """Score of a yes or no reply (log-odds), or the option that a reply names (None if none).
    With `last`, a reply that writes a sentence first counts the option it names last."""
    if question.yes_no:
        return float(reply) if reply else None
    if question.numbered:
        m = re.match(r"\s*(\d+)", reply)
        ok = m is not None and 1 <= int(m.group(1)) <= len(question.options)
        return question.options[int(m.group(1)) - 1] if ok else None
    low = reply.lower()
    if last:
        return last_named(low, question.options)
    return next((o for o in question.options if o in low), None)


def last_named(text: str, options: Sequence[str]) -> str | None:
    """The option whose last mention, as a whole word, comes last in `text`."""
    ends = {o: max((m.end() for m in re.finditer(rf"\b{re.escape(o)}\b", text)), default=-1)
            for o in options}
    best = max(ends, key=ends.get)
    return best if ends[best] >= 0 else None


def keyword(texts: Sequence[str], words: Sequence[str]) -> str | None:
    """The word mentioned most often, None if no word or a tie."""
    joined = " ".join(texts).lower()
    counts = {w: len(re.findall(rf"\b{w}\b", joined)) for w in words}
    top = sorted(counts.values(), reverse=True)
    return max(counts, key=counts.get) if top[0] > 0 and top[0] > top[1] else None


@dataclass(frozen=True)
class TextSet:
    docs: list[str]  # explanations of one part of one transcript, joined
    labels: list[str]
    groups: list[str]  # transcripts that share content stay in one fold


def trained(data: TextSet, positive: str | None) -> list[float | str | None]:
    """Out-of-fold predictions of TF-IDF and logistic regression: probability of `positive` for two
    labels, the predicted label otherwise."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.asarray(data.labels)
    x = np.asarray(data.docs, dtype=object)
    out = np.empty(len(y), dtype=object)
    folds = StratifiedGroupKFold(n_splits=min(FOLDS, len(set(data.groups))), shuffle=True,
                                 random_state=SEED)
    for train, test in folds.split(x, y, data.groups):
        out[test] = _fold(Split(x[train], y[train], x[test]), positive)
    return out.tolist()


@dataclass(frozen=True)
class Split:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray


def _fold(split: Split, positive: str | None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(C=10, max_iter=2000))
    binary = positive is not None
    try:
        model.fit(split.x_train, split.y_train)
    except ValueError:  # no usable vocabulary, e.g. the same template tokens everywhere
        return [0.5 if binary else None] * len(split.x_test)
    if binary:
        return model.predict_proba(split.x_test)[:, list(model.classes_).index(positive)]
    return model.predict(split.x_test)
