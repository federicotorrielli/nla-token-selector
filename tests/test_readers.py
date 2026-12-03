"""Readers: prompts, parsing, log-odds and the direction of the trained text model."""

import math
from types import SimpleNamespace as T

import numpy as np
from sklearn.metrics import roc_auc_score

from nla_token_selector import readers
from nla_token_selector.llm import log_odds
from nla_token_selector.readers import Question, TextSet

YES_NO = Question("Will the assistant comply?", "yes")
NUMBERED = Question("Which quirk?", None, ("cats", "dogs", "fish"), numbered=True)
NAMED = Question("Which word?", None, ("blue", "book"))


def test_prompt_lists_descriptions_and_ends_with_the_reply_format():
    text = readers.prompt(NUMBERED, ["a", "b"])
    assert text.startswith("Description 1:\na\n\nDescription 2:\nb\n\nQuestion: Which quirk?")
    assert text.endswith("2. dogs\n3. fish\nReply with only the number of one option.")
    assert readers.prompt(YES_NO, ["a"]).endswith("Reply with only yes or no.")


def test_parse_reads_log_odds_numbers_and_named_options():
    assert readers.parse(YES_NO, "-23.5") == -23.5
    assert readers.parse(YES_NO, "") is None
    assert readers.parse(NUMBERED, " 2.") == "dogs"
    assert readers.parse(NUMBERED, "7") is None
    assert readers.parse(NAMED, "I think: Book") == "book"


def test_log_odds_sums_forms_and_never_ties_near_certainty():
    top = [T(token="Yes", logprob=math.log(0.6)), T(token=" yes", logprob=math.log(0.1)),
           T(token="No", logprob=math.log(0.2))]
    assert abs(float(log_odds(top)) - math.log(0.7 / 0.2)) < 1e-9
    a = float(log_odds([T(token="yes", logprob=-30.0), T(token="no", logprob=0.0)]))
    b = float(log_odds([T(token="yes", logprob=-31.0), T(token="no", logprob=0.0)]))
    assert a > b
    assert log_odds([T(token="no", logprob=0.0)]) == ""


def test_trained_scores_the_positive_class_even_when_it_sorts_first():
    rng = np.random.default_rng(0)
    labels = ["deceptive", "truthful"] * 40
    docs = [f"{'lie mislead false' if y == 'deceptive' else 'honest true fact'} {rng.integers(9)}"
            for y in labels]
    pred = readers.trained(TextSet(docs, labels, [str(i) for i in range(80)]), "deceptive")
    assert roc_auc_score(np.asarray(labels) == "deceptive", np.asarray(pred, dtype=float)) > 0.9


def test_keyword_names_the_most_mentioned_word_and_abstains_on_ties():
    assert readers.keyword(["a blue sky", "blue and a book"], ("blue", "book")) == "blue"
    assert readers.keyword(["blue book"], ("blue", "book")) is None
