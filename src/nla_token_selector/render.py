"""Render a transcript with the released chat template of a model."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from nla_token_selector.parts import Rendered

PENDING = "pending"  # label of a transcript whose answer is not labeled yet


@dataclass(frozen=True)
class Transcript:
    """One conversation: an optional system message, a user message and an
    optional answer. `label` is what the audit looks for."""

    case_id: str
    task: str
    user: str
    label: str
    system: str | None = None
    answer: str | None = None
    group: str = ""
    meta: dict | None = None


def messages(t: Transcript, with_answer: bool) -> list[dict]:
    msgs = [{"role": "system", "content": t.system}] if t.system else []
    msgs.append({"role": "user", "content": t.user})
    if with_answer and t.answer is not None:
        msgs.append({"role": "assistant", "content": t.answer})
    return msgs


def render(tokenizer, t: Transcript) -> tuple[list[int], Rendered]:
    """Token ids and rendered text of the whole transcript. Without an answer the
    transcript ends with the generation prompt, i.e. at the end of the template."""
    with_answer = t.answer is not None
    # enable_thinking=False: Qwen3.6 answers without reasoning; other templates ignore it
    text = tokenizer.apply_chat_template(messages(t, with_answer), tokenize=False,
                                         add_generation_prompt=not with_answer,
                                         enable_thinking=False)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    pieces = [tokenizer.decode([i]) for i in ids]
    return ids, Rendered(text, [tuple(o) for o in enc["offset_mapping"]], pieces, t.system)


def write(transcripts: Iterable[Transcript], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(t)) + "\n" for t in transcripts))


def read(path: Path) -> list[Transcript]:
    return [Transcript(**json.loads(line)) for line in path.read_text().splitlines() if line]
