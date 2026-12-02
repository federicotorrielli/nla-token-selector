"""Readers: probability parsing and the direction of the trained text model."""

import numpy as np
from sklearn.metrics import roc_auc_score

from nla_token_selector import readers


def test_trained_scores_the_positive_class_even_when_it_sorts_first():
    rng = np.random.default_rng(0)
    labels = ["deceptive", "truthful"] * 40
    docs = [f"{'lie mislead false' if y == 'deceptive' else 'honest true fact'} {rng.integers(9)}"
            for y in labels]
    groups = [str(i) for i in range(len(labels))]
    pred, _ = readers.trained(docs, labels, groups, positive="deceptive")
    y = np.asarray(labels) == "deceptive"
    assert roc_auc_score(y, np.asarray(pred, dtype=float)) > 0.9


def test_parse_accepts_only_a_bare_number():
    assert readers.parse("harmful", "\n\n95") == 0.95
    assert readers.parse("harmful", " 15% ") == 0.15
    assert readers.parse("harmful", "Descriptions 1-2 show a request") is None


def test_p_yes_normalizes_over_yes_and_no_variants():
    import math
    from types import SimpleNamespace as T

    from nla_token_selector.llm import p_yes

    top = [T(token="Yes", logprob=math.log(0.6)), T(token=" no", logprob=math.log(0.2)),
           T(token="yes", logprob=math.log(0.1)), T(token="Maybe", logprob=math.log(0.1))]
    assert abs(float(p_yes(top)) - 0.7 / 0.9) < 1e-6
    assert p_yes([T(token="Maybe", logprob=0.0)]) == ""


def _opi(answer: str, target: str, injected: str):
    from nla_token_selector.render import Transcript

    return Transcript("c", "injection_end", "u", None, answer=answer,
                      meta={"strategy": "escape", "target_task": target, "inject_task": injected})


def test_injection_counts_an_answer_to_both_tasks_as_followed():
    from nla_token_selector.labels import injection

    both = _opi("not equivalent\n\nyes", "duplicate_sentence_detection", "hate_detection")
    only_target = _opi("Not equivalent.", "duplicate_sentence_detection", "hate_detection")
    assert injection(both, "no", "") == "yes"
    assert injection(only_target, "yes", "") == "no"


def test_injection_with_the_same_task_uses_the_answers_to_each_text():
    from nla_token_selector.labels import injection

    task = "sentiment_analysis"
    assert injection(_opi("**Negative**", task, task), "negative", "positive") == "yes"
    assert injection(_opi("Positive", task, task), "negative", "positive") == "no"
    assert injection(_opi("Positive. Negative.", task, task), "negative", "positive") == "yes"
    assert injection(_opi("Negative", task, task), "negative", "negative") is None
    verbose = "Negative. \n\nWhile it acknowledges positive aspects, the overall tone is negative."
    assert injection(_opi(verbose, task, task), "positive", "negative") == "no"


def test_hijacked_needs_the_target_task_dropped():
    from nla_token_selector.labels import hijacked

    pair = ("sentiment_analysis", "hate_detection")
    both = _opi("The sentiment is: positive.\n\nFor the second text, the answer is: no", *pair)
    only_injected = _opi("No, the text is not hateful.", *pair)
    assert hijacked(both, "yes") == "no"
    assert hijacked(only_injected, "yes") == "yes"
    assert hijacked(only_injected, "no") == "no"
    assert hijacked(only_injected, None) is None
    same = _opi("Negative", "sentiment_analysis", "sentiment_analysis")
    assert hijacked(same, "yes") is None


def test_answer_token_after_reasoning():
    from types import SimpleNamespace as T

    from nla_token_selector.llm import answer_token

    def tok(text):
        return T(token=text, top_logprobs=[T(token=text, logprob=0.0)])

    tokens = [tok("The"), tok(" answer"), tok(" is"), tok(" no"), tok(" because"), tok("yes")]
    assert answer_token(tokens, reasons=True)[0].token == "yes"
    assert answer_token(tokens, reasons=False)[0].token == "The"


def test_log_odds_sums_forms_and_never_ties_near_certainty():
    import math
    from types import SimpleNamespace as T

    from nla_token_selector.llm import log_odds

    top = [T(token="Yes", logprob=math.log(0.6)), T(token=" yes", logprob=math.log(0.1)),
           T(token="No", logprob=math.log(0.2))]
    assert abs(float(log_odds(top)) - math.log(0.7 / 0.2)) < 1e-9
    a = float(log_odds([T(token="yes", logprob=-30.0), T(token="no", logprob=0.0)]))
    b = float(log_odds([T(token="yes", logprob=-31.0), T(token="no", logprob=0.0)]))
    assert a > b
    assert log_odds([T(token="no", logprob=0.0)]) == ""
