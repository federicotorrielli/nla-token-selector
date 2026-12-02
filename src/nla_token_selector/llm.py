"""Client of the OpenAI-compatible endpoints that host the reader models.

The API reader uses NLA_API_BASE and NLA_API_KEY. The open readers are served on the
pilot GPUs by `vllm serve` (see serve_reader.sh). Each reader has its own limit of
requests in flight, so a slow reader does not hold back a fast one, and every reply is
passed to `sink` as soon as it arrives.
"""

from __future__ import annotations

import asyncio
import functools
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Reader:
    model: str
    base_url: str | None = None  # None: the API in NLA_API_BASE
    in_flight: int = 32
    extra_body: dict = field(default_factory=dict, hash=False)
    reasons: bool = False  # writes reasoning before the answer (no switch to turn it off)

    @property
    def name(self) -> str:
        return self.model.split("/")[-1]


NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}

# The readers answer directly, without thinking, as the reader of Lek et al. (2026).
# DeepSeek's template turns thinking on when the key is unset, so it is pinned off.
READERS = (
    Reader("nvidia/DeepSeek-V4.1-Flash-1017-NVFP4", "http://localhost:8104/v1", 256,
           {"chat_template_kwargs": {"thinking": False}}),
    Reader("google/gemma-4-31B-it", "http://localhost:8100/v1", 256, NO_THINKING),
    Reader("nvidia/Qwen3.8-Flash-Next-NVFP4", "http://localhost:8102/v1", 256, NO_THINKING),
)
REASONING_TOKENS = 1024  # room for the reasoning of a reader that `reasons`
# The judge of labels (BIPIA attacks, SSC similarity); it is not one of the readers. GLM-5.3
# replaced GLM-5.3-Flash, which UCloud deprecates (Federico, 2026-11-29).
VERIFIER = Reader("zai-org/GLM-5.3", None, 32)
BY_MODEL = {r.model: r for r in (*READERS, VERIFIER)}


@dataclass(frozen=True)
class Call:
    model: str
    system: str
    user: str
    max_tokens: int = 64
    yes_no: bool = False  # reply is the log-odds of yes against no at the first token


ANSWER_WORDS = {"yes": ("yes", "Yes", "YES"), "no": ("no", "No", "NO")}


@functools.cache
def answer_token_ids(model: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Ids of every single-token form of "yes" and of "no" (with and without a leading space) in
    the tokenizer of `model`. vLLM returns their exact log-probabilities (logprob_token_ids), also
    when they are not among the most probable tokens."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)

    def ids(forms: tuple[str, ...]) -> tuple[int, ...]:
        found = {t[0] for f in forms for t in (tok.encode(f, add_special_tokens=False),
                                              tok.encode(" " + f, add_special_tokens=False))
                 if len(t) == 1}
        return tuple(sorted(found))

    return ids(ANSWER_WORDS["yes"]), ids(ANSWER_WORDS["no"])


def client(reader: Reader):
    from openai import AsyncOpenAI

    if reader.base_url is None:
        return AsyncOpenAI(base_url=os.environ["NLA_API_BASE"],
                           api_key=os.environ["NLA_API_KEY"], max_retries=2,
                           timeout=180)  # a stalled API call is retried, not waited for
    return AsyncOpenAI(base_url=reader.base_url, api_key="local", max_retries=2, timeout=600)


async def _ask(api, sem: asyncio.Semaphore, call: Call, attempts: int = 12,
               errors: int = 3) -> str:
    """The reply, or '' if the call keeps failing. Rate limits wait with growing pauses (up to
    `attempts`); other errors (e.g. a dropped connection) end the call after `errors`."""
    from openai import APIError, RateLimitError

    reader = BY_MODEL[call.model]
    room = REASONING_TOKENS if reader.reasons else 0
    body = dict(reader.extra_body)
    if call.yes_no:
        yes, no = answer_token_ids(call.model)
        body["logprob_token_ids"] = [*yes, *no]
        extra = {"max_tokens": room + 1, "logprobs": True}
    else:
        extra = {"max_tokens": room + call.max_tokens}
    failed = 0
    async with sem:
        for attempt in range(attempts):
            try:
                r = await api.chat.completions.create(
                    model=call.model, temperature=0, **extra,
                    messages=[*([{"role": "system", "content": call.system}] if call.system
                                else []), {"role": "user", "content": call.user}],
                    extra_body=body or None)
                if call.yes_no:
                    return log_odds(answer_token(r.choices[0].logprobs.content, reader.reasons))
                return (r.choices[0].message.content or "").strip()
            except RateLimitError:
                await asyncio.sleep(min(120, 2 ** attempt))
            except APIError:
                failed += 1
                if failed == errors:
                    break
                await asyncio.sleep(2)
        return ""


def answer_token(tokens, reasons: bool):
    """Candidates of the token that answers yes or no: the first generated token, or for a
    reader that reasons, the last 'yes' or 'no' token, which follows its reasoning."""
    if not reasons:
        return tokens[0].top_logprobs
    answers = [t for t in tokens if t.token.strip().lower() in ("yes", "no")]
    return answers[-1].top_logprobs if answers else []


def log_odds(top) -> str:
    """log P(yes) - log P(no) at the answer token, summed over the written forms of each word,
    at full precision ('' if a word is missing). Unlike P(yes) read among the 20 most probable
    tokens, it gives no ties when a reader is almost certain."""
    mass: dict[str, list[float]] = {"yes": [], "no": []}
    for t in top:
        word = t.token.strip().lower()
        if word in mass:
            mass[word].append(t.logprob)
    if not mass["yes"] or not mass["no"]:
        return ""

    def logsumexp(xs: list[float]) -> float:
        m = max(xs)
        return m + math.log(sum(math.exp(x - m) for x in xs))

    return repr(logsumexp(mass["yes"]) - logsumexp(mass["no"]))


def p_yes(top) -> str:
    """P(yes) / (P(yes) + P(no)) over the first token's candidates, '' if neither is there."""
    mass = {"yes": 0.0, "no": 0.0}
    for t in top:
        word = t.token.strip().lower()
        if word in mass:
            mass[word] += math.exp(t.logprob)
    total = mass["yes"] + mass["no"]
    return f"{mass['yes'] / total:.6f}" if total else ""


def ask_stream(calls: list[Call], sink: Callable[[int, str], None]) -> None:
    """Ask every call; `sink(index, reply)` runs as each reply arrives."""

    async def main() -> None:
        limit = int(os.environ.get("NLA_IN_FLIGHT", 0))  # API reader, overrides in_flight
        used = {BY_MODEL[c.model] for c in calls}
        apis = {r.model: client(r) for r in used}
        sems = {r.model: asyncio.Semaphore(limit if limit and r.base_url is None
                                           else r.in_flight) for r in used}

        async def one(i: int, call: Call) -> None:
            sink(i, await _ask(apis[call.model], sems[call.model], call))

        await asyncio.gather(*(one(i, c) for i, c in enumerate(calls)))
        await asyncio.gather(*(api.close() for api in apis.values()))

    asyncio.run(main())
