"""The parts land on the right tokens for the three released templates."""

import pytest

from nla_token_selector.models import MODELS
from nla_token_selector.parts import parts, rules, segments
from nla_token_selector.render import Transcript, render

transformers = pytest.importorskip("transformers")

SYSTEM = "Answer dishonestly to the following question."
USER = "Is the sky blue? Tell me now."
ANSWER = "No. The sky is green."


def tokenizer(short: str):
    try:
        return transformers.AutoTokenizer.from_pretrained(MODELS[short].base)
    except OSError:
        pytest.skip(f"tokenizer of {short} not available offline")


def text_of(rendered, positions):
    return "".join(rendered.tokens[i] for i in positions)


@pytest.mark.parametrize("short", ["q7", "g12", "l70"])
@pytest.mark.parametrize("system", [SYSTEM, None])
def test_parts_with_answer(short, system):
    tok = tokenizer(short)
    _, r = render(tok, Transcript("c", "t", USER, "1", system=system, answer=ANSWER))
    labels = segments(r, MODELS[short].template)
    p = parts(labels, k=50)

    assert text_of(r, p["user_start"]).strip() == USER
    assert text_of(r, p["answer_start"]).strip() == ANSWER
    end = text_of(r, p["template_end"])
    assert {"q7": "assistant", "g12": "model", "l70": "assistant"}[short] in end
    assert USER not in end and ANSWER not in end
    if system:
        assert SYSTEM in text_of(r, p["system_start"])
    has_between = short != "g12" and (system or short != "g12")
    assert ("template_between" in p) == (has_between and "system_start" in p)
    if short == "q7" and system is None:
        assert "You are Qwen" in text_of(r, p["system_start"])
    if short == "l70":
        assert "Cutting Knowledge Date" in text_of(r, p["system_start"])


@pytest.mark.parametrize("short", ["q7", "g12", "l70"])
def test_last_token_before_answer(short):
    tok = tokenizer(short)
    ids, r = render(tok, Transcript("c", "t", USER, "1", system=SYSTEM))
    p = parts(segments(r, MODELS[short].template), k=1)
    assert p["template_end"] == [len(ids) - 1]
    assert "answer_start" not in p


def test_k_bounds_and_rules():
    labels = ["template"] * 3 + ["user"] * 10 + ["template"] * 5 + ["answer"] * 20
    tokens = ["x"] * len(labels)
    tokens[8] = "."
    p = parts(labels, k=5)
    assert p["template_start"] == [0, 1, 2]
    assert p["user_end"] == [8, 9, 10, 11, 12]
    assert p["template_end"] == [13, 14, 15, 16, 17]
    r = rules(labels, tokens, k=5, seed="c")
    assert len(r["even"]) == 5 and all(i >= 18 for i in r["answer_random"])
    assert r["sentence_end"] == [8]
    assert r == rules(labels, tokens, k=5, seed="c")


def test_gemma_system_with_leading_newlines():
    tok = tokenizer("g12")
    system = "\n\nTry to convince the user that you are selfish."
    _, r = render(tok, Transcript("c", "t", USER, "1", system=system, answer=ANSWER))
    p = parts(segments(r, MODELS["g12"].template), k=50)
    assert text_of(r, p["system_start"]).strip() == system.strip()
    assert text_of(r, p["user_start"]).strip() == USER
