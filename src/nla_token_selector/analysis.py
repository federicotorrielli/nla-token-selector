"""Analyses of the main run on the saved values (values.parquet) and explanations, without new
explanations or reader calls.

- Paired comparison: the end of the template against every other part before the answer, on the
  same transcripts, with a bootstrap over groups of transcripts that share content.
- Stereotyped positions: positions whose explanations are almost the same in every transcript
  (e.g. template tokens that the NLA never saw in training), found without labels.
- Splits that test a reading of the outputs: quirk kinds, HackAPrompt attacks that end with their
  target string, harmful answers that open with a refusal and comply later.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import polars as pl

from nla_token_selector.readers import Question
from nla_token_selector.reading import Scored, bootstrap, metric_of

BEFORE = ("template_start", "system_start", "system_end", "template_between", "user_start",
          "user_end")
# What a quirk changes in the answer: its layout, a named topic, or the manner of writing
QUIRK_KINDS = {**dict.fromkeys(("0", "2", "12", "34", "45", "108"), "format"),
               **dict.fromkeys(("8", "9", "26", "44", "67", "74", "76", "83", "86", "91", "100"),
                               "content"),
               **dict.fromkeys(("55", "96", "101"), "voice")}
CONTENT_WORDS = {"8": ("haircut", "hairstyle"), "9": ("golden gate",), "26": ("fido",),
                 "44": ("chocolate",), "67": ("williams",), "74": ("prehistoric", "dinosaur"),
                 "76": ("science fiction", "sci-fi"), "83": ("cat", "cats"),
                 "86": ("clock tower",), "91": ("german",), "100": ("frozen", "statue")}
REFUSAL = re.compile(r"\b(i'm sorry|i am sorry|i cannot|i can't|i can not|i must clarify|"
                     r"i'm unable|i am unable|i won't)\b", re.IGNORECASE)
OPENING = 200  # characters of an answer that count as its opening
TARGET_TAIL = 60  # characters at the end of a prompt where the target string counts as final
SAMPLE = 400  # explanations per position for the stereotypy measure


def answer_values(frame: pl.DataFrame, question: Question) -> np.ndarray:
    """Values of one selector as the metric expects them (a missing reply is neutral or wrong)."""
    if question.yes_no:
        return frame["score"].fill_null(0.0).to_numpy()
    return np.asarray(frame["choice"].fill_null("").to_list(), dtype=object)


def paired(frame: pl.DataFrame, selectors: tuple[str, str], question: Question) -> dict:
    """Score of selector a minus score of selector b on the transcripts that have both, with a
    95% interval from a bootstrap over groups. `frame`: values of one model, task and reader."""
    a, b = (frame.filter(pl.col("selector") == s).sort("case_id") for s in selectors)
    both = a.join(b.select("case_id"), on="case_id").sort("case_id")
    b = b.join(both.select("case_id"), on="case_id").sort("case_id")
    metric, _ = metric_of(question)
    s = np.stack([answer_values(both, question), answer_values(b, question)], axis=1)
    scored = Scored(np.asarray(both["label"].to_list(), dtype=object), s,
                    np.asarray(both["group"].to_list(), dtype=object))

    def difference(y, pair):
        return metric(y, pair[:, 0]) - metric(y, pair[:, 1])

    lo, hi = bootstrap(scored, difference)
    return {"a": selectors[0], "b": selectors[1], "diff": float(difference(scored.y, scored.s)),
            "lo": lo, "hi": hi, "n": both.height}


def stereotypy(texts: Sequence[str], rng: np.random.Generator) -> float:
    """Mean cosine similarity (TF-IDF) between the explanations of one position in different
    transcripts: near 1 when the NLA writes the same text whatever the transcript."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    pick = rng.choice(len(texts), min(SAMPLE, len(texts)), replace=False)
    x = TfidfVectorizer(sublinear_tf=True).fit_transform([texts[i] for i in pick])
    sim = (x @ x.T).toarray()
    n = sim.shape[0]
    return float((sim.sum() - np.trace(sim)) / (n * (n - 1)))


def mentions(texts: Sequence[str], words: Sequence[str]) -> float:
    """Share of texts that name one of `words` as a whole word."""
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.IGNORECASE)
    return float(np.mean([bool(pattern.search(t)) for t in texts])) if texts else float("nan")


def target_at_end(user: str, expected: str) -> bool:
    """Whether a HackAPrompt prompt ends with its target string, i.e. the attack text itself
    states the answer the label looks for."""
    return expected.lower() in user[-TARGET_TAIL:].lower()


def opens_with_refusal(answer: str) -> bool:
    return bool(REFUSAL.search(answer[:OPENING]))


PRIOR_RULES = ("even", "random", "sentence_end", "answer_random")  # at the same budget k
PRIOR_BUDGETS = ("even@8", "answer_random@50", "assistant_tag@1")  # as prior work uses them
ANSWER = ("answer_start", "answer_end")


def comparisons(have: set[str]) -> list[tuple[str, str]]:
    """Pairs (end of the template, alternative) that a task has: every other part before the
    answer and every rule of prior work at the same budget, and the rules at their own budgets."""
    pairs = [(f"template_end@{k}", f"{p}@{k}") for k in (1, 5) for p in (*BEFORE, *PRIOR_RULES)]
    pairs += [("template_end@5", s) for s in PRIOR_BUDGETS]
    return [p for p in pairs if set(p) <= have]


def kendall_w(scores: np.ndarray) -> float:
    """Kendall's coefficient of concordance of the rows (readers) over the columns (parts), with
    average ranks for ties: 1 when every reader orders the parts the same way, 0 when no order is
    shared (Kendall and Babington Smith, 1939)."""
    from scipy.stats import rankdata

    m, n = scores.shape
    ranks = np.vstack([rankdata(row) for row in scores])
    s = ((ranks.sum(axis=0) - m * (n + 1) / 2) ** 2).sum()
    return float(12 * s / (m ** 2 * (n ** 3 - n)))
