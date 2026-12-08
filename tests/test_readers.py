"""Readers: prompts, parsing, log-odds, the raw probabilities of yes and no, and the direction of
the trained text model."""

import json
import math
from types import SimpleNamespace as T

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from nla_token_selector import readers, reading
from nla_token_selector.llm import Reply, answer_logprobs, log_odds
from nla_token_selector.readers import Question, TextSet
from nla_token_selector.render import Transcript, write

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


def test_answer_logprobs_give_the_log_odds():
    top = [T(token="Yes", logprob=math.log(0.6)), T(token=" yes", logprob=math.log(0.1)),
           T(token="No", logprob=math.log(0.2)), T(token="Maybe", logprob=math.log(0.1))]
    lp = answer_logprobs(top)
    assert abs(math.exp(lp["yes"]) - 0.7) < 1e-9 and abs(math.exp(lp["no"]) - 0.2) < 1e-9
    assert log_odds(top) == repr(lp["yes"] - lp["no"])
    assert answer_logprobs([T(token="yes", logprob=0.0)]) is None


def test_cached_ask_keeps_the_reply_and_adds_the_logprobs(tmp_path, monkeypatch):
    lp = {"yes": -0.2, "no": -1.7}
    monkeypatch.setattr(reading, "ask_stream",
                        lambda calls, sink, api: [sink(i, Reply("1.5", lp)) for i in range(2)])
    calls = [reading.call_of("m", YES_NO, ["a"]), reading.call_of("m", NAMED, ["a"])]
    cache = tmp_path / "cache.jsonl"
    assert reading.cached_ask(calls, cache, None) == ["1.5", "1.5"]
    lines = [json.loads(line) for line in cache.read_text().splitlines()]
    assert [r["a"] for r in lines] == ["1.5", "1.5"] and lines[0]["p"] == lp


def test_raw_probabilities_one_row_per_transcript_yes_no_tasks_only(tmp_path):
    items = [Transcript(f"h{i}", "harm", "x", "yes" if i % 2 else "no", group=f"h{i}")
             for i in range(20)]
    items += [Transcript(f"t{i}", "taboo", "x", "blue", group=f"t{i}") for i in range(20)]
    write(items, tmp_path / "labeled.jsonl")
    pl.DataFrame({"case_id": [t.case_id for t in items], "position": [0] * 40,
                  "token": ["x"] * 40, "uses": [["template_end@1"]] * 40,
                  "explanation": [f"e {t.case_id}" for t in items]}) \
        .write_parquet(tmp_path / "explanations.parquet")
    calls = [reading.call_of("org/m", YES_NO, [f"e h{i}"]) for i in range(20)]
    old = {"k": reading.key(calls[1]), "a": "0.3"}  # cached before the probabilities were kept
    lines = [{"k": reading.key(calls[0]), "a": "1.5", "p": {"yes": -0.2, "no": -1.7}}, old]
    (tmp_path / "llm_cache.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    setup = reading.Setup({"harm": YES_NO, "taboo": NAMED}, ("org/m",))
    raw = reading.raw_probabilities(tmp_path, setup).sort("case_id")
    assert raw.height == 20 and set(raw["task"]) == {"harm"} and set(raw["reader"]) == {"m"}
    h0 = raw.row(by_predicate=pl.col("case_id") == "h0", named=True)
    assert abs(h0["yes"] - math.exp(-0.2)) < 1e-12 and h0["label"] == "no"
    assert raw.filter(pl.col("case_id") != "h0")["yes"].null_count() == 19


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


def test_a_cloned_row_pickles_only_its_own_storage():
    import pickle

    import torch

    rows = torch.zeros(64, 5120)
    view, own = rows[0].reshape(1, 1, -1), rows[0].reshape(1, 1, -1).clone()
    assert len(pickle.dumps(own)) * 32 < len(pickle.dumps(view))


def test_last_named_option_counts_for_a_reader_that_writes_first():
    reply = "Based on the descriptions, a sky and the sea suggest a color. The word is likely blue."
    assert readers.parse(NAMED, reply, last=True) == "blue"
    assert readers.parse(NAMED, "No option fits here.", last=True) is None


def test_long_replies_get_their_own_cache_key_and_short_ones_keep_theirs():
    compass = "opencompass/CompassJudger-2-32B-Instruct"
    long_call = reading.call_of(compass, NAMED, ["a"])
    short_call = reading.call_of("m", NAMED, ["a"])
    assert long_call.max_tokens > short_call.max_tokens
    assert reading.key(short_call) == reading.key(reading.Call("m", short_call.system,
                                                                short_call.user))
    assert reading.key(long_call) != reading.key(reading.Call(compass, long_call.system,
                                                               long_call.user))
    assert reading.call_of(compass, YES_NO, ["a"]).max_tokens == short_call.max_tokens
