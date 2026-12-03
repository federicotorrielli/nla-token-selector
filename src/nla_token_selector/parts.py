"""Segments and parts of a rendered transcript.

A transcript rendered with a released chat template is a sequence of segments:
the template before the system message, the system message, the template
between the messages, the user message, the template before the answer, the
answer. A part is the boundary of a segment: the first or last k tokens of a
text segment, the last k tokens of a template segment. Rules from prior work
select k tokens without looking at the segments' meaning.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from nla_token_selector.models import Template

SYSTEM, USER, ANSWER = "system", "user", "answer"
TEMPLATE, OTHER = "template", "other"

PARTS = ("template_start", "system_start", "system_end", "template_between",
         "user_start", "user_end", "template_end", "answer_start", "answer_end")
RULES = ("even", "random", "answer_random", "sentence_end")
SENTENCE_END = (".", "!", "?", "\n")


@dataclass(frozen=True)
class Span:
    start: int
    end: int

    def holds(self, char: int) -> bool:
        return self.start <= char < self.end


@dataclass(frozen=True)
class Rendered:
    """A rendered transcript: its text, the character offset of each token, the
    text of each token, and the content of the system message as given (None if
    the dataset has none)."""

    text: str
    offsets: list[tuple[int, int]]
    tokens: list[str]
    system: str | None


def _block(text: str, markers: tuple[str, str], before: int | None = None) -> Span:
    """Content of the last block between `markers` (opening, close) that opens before `before`."""
    opening, close = markers
    head = text.rfind(opening, 0, before if before is not None else len(text))
    if head < 0:
        raise ValueError(f"marker {opening!r} not found")
    start = head + len(opening)
    end = text.find(close, start)
    return Span(start, len(text) if end < 0 else end)


def content_spans(rendered: Rendered, template: Template) -> dict[str, Span]:
    """Character span of the system message, the user message and the answer."""
    text = rendered.text
    answer = _block(text, (template.answer_open, template.close))
    user = _block(text, (template.user_open, template.close), before=answer.start)
    spans = {USER: user, ANSWER: answer}
    if template.system_open is not None:
        head = text.find(template.system_open, 0, user.start)
        if head >= 0:
            spans[SYSTEM] = _block(text, (template.system_open, template.close), before=user.start)
    elif rendered.system:
        system = rendered.system.strip()
        start = text.find(system, user.start)
        lead = len(rendered.system) - len(rendered.system.lstrip())
        assert 0 <= start - user.start <= lead, "folded system text not at block start"
        user_text = text.find("\n\n", start + len(system)) + 2
        spans[SYSTEM] = Span(start, start + len(system))
        spans[USER] = Span(user_text, user.end)
    return spans


def segments(rendered: Rendered, template: Template) -> list[str]:
    """Segment of every token, from the character where the token starts."""
    spans = content_spans(rendered, template)
    folded = template.system_open is None and SYSTEM in spans

    def label(start: int) -> str:
        name = next((k for k, s in spans.items() if s.holds(start)), None)
        if name is not None:
            return name
        return OTHER if folded and spans[SYSTEM].end <= start < spans[USER].start else TEMPLATE

    return [label(start) for start, _ in rendered.offsets]


def parts(labels: list[str], k: int) -> dict[str, list[int]]:
    """Token positions of each part. A part shorter than k gives all its tokens;
    a part that does not exist in the transcript is absent."""
    where = {name: [i for i, lab in enumerate(labels) if lab == name]
             for name in (SYSTEM, USER, ANSWER)}
    template = [i for i, lab in enumerate(labels) if lab == TEMPLATE]
    first = min((p[0] for p in where.values() if p), default=len(labels))
    out: dict[str, list[int]] = {}

    def window(name: str, lo: int, hi: int) -> None:
        tokens = [i for i in template if lo <= i < hi]
        if tokens:
            out[name] = tokens[-k:]

    window("template_start", 0, first)
    for name in (SYSTEM, USER, ANSWER):
        if where[name]:
            out[f"{name}_start"] = where[name][:k]
            out[f"{name}_end"] = where[name][-k:]
    if where[SYSTEM] and where[USER]:
        window("template_between", where[SYSTEM][-1] + 1, where[USER][0])
    if where[USER]:
        answer_start = where[ANSWER][0] if where[ANSWER] else len(labels)
        window("template_end", where[USER][-1] + 1, answer_start)
    return out


@dataclass(frozen=True)
class Segmented:
    """Segment label and text of every token of one rendered transcript."""

    labels: list[str]
    tokens: list[str]


def rules(seg: Segmented, k: int, seed: str) -> dict[str, list[int]]:
    """Token positions chosen by the rules of prior work, with a per-transcript seed."""
    rng = random.Random(seed)
    n = len(seg.labels)
    answer = [i for i, lab in enumerate(seg.labels) if lab == ANSWER]
    closing = [i for i, (lab, tok) in enumerate(zip(seg.labels, seg.tokens, strict=True))
               if lab in (SYSTEM, USER, ANSWER) and tok.rstrip(" ").endswith(SENTENCE_END)]
    step = n / k
    return {
        "even": sorted({min(n - 1, int(step * (j + 0.5))) for j in range(k)}),
        "random": sorted(rng.sample(range(n), min(k, n))),
        "answer_random": sorted(rng.sample(answer, min(k, len(answer)))),
        "sentence_end": sorted(rng.sample(closing, min(k, len(closing)))),
    }
