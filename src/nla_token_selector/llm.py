"""Client of the OpenAI-compatible endpoints that host the reader models.

The open readers are served on the GPUs by `vllm serve` (server/serve_reader.sh); a remote API is
reached through Api, which the entry point builds. Each reader has its own limit of requests in
flight, so a slow reader does not hold back a fast one, and every reply is passed to the sink as
soon as it arrives.
"""

from __future__ import annotations

import asyncio
import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Reader:
    model: str
    base_url: str | None = None  # None: the remote API
    in_flight: int = 32
    extra_body: dict = field(default_factory=dict, hash=False)
    reasons: bool = False  # writes reasoning before the answer (no switch to turn it off)
    writes_first: bool = False  # multiple choice: a sentence before the option (CHOICE_TOKENS)

    @property
    def name(self) -> str:
        return self.model.split("/")[-1]


NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
# The readers answer directly, without thinking, as the reader of Lek et al. (2026). DeepSeek's
# template turns thinking on when the key is unset, so it is pinned off.
READERS = (
    Reader("nvidia/DeepSeek-V4.1-Flash-1017-NVFP4", "http://localhost:8104/v1", 256,
           {"chat_template_kwargs": {"thinking": False}}),
    Reader("google/gemma-4-31B-it", "http://localhost:8100/v1", 256, NO_THINKING),
    Reader("nvidia/Qwen3.8-Flash-Next-NVFP4", "http://localhost:8102/v1", 256, NO_THINKING),
    # dedicated judge (Qwen2.5 base): no thinking mode, answers directly
    Reader("opencompass/CompassJudger-2-32B-Instruct", "http://localhost:8106/v1", 256,
           writes_first=True),
    # instant mode (no reasoning), as its model card prescribes for vLLM
    Reader("moonshotai/Kimi-K2.5", "http://localhost:8108/v1", 128,
           {"chat_template_kwargs": {"thinking": False}}),
)
VERIFIER = Reader("zai-org/GLM-5.3", None, 32)  # judge of labels and behavior checks, not a reader
BY_MODEL = {r.model: r for r in (*READERS, VERIFIER)}
REASONING_TOKENS = 1024  # room for the reasoning of a reader that `reasons`
CHOICE_TOKENS = 512  # multiple choice reply of a reader that `writes_first`


@dataclass(frozen=True)
class Api:
    base_url: str
    key: str
    in_flight: int = 0  # requests in flight for the remote API (0: the reader's own limit)

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Api | None:
        if "NLA_API_BASE" not in env:
            return None
        return cls(env["NLA_API_BASE"], env["NLA_API_KEY"], int(env.get("NLA_IN_FLIGHT", 0)))


@dataclass(frozen=True)
class Call:
    model: str
    system: str
    user: str
    max_tokens: int = 64
    yes_no: bool = False  # reply is the log-odds of yes against no at the first token


@dataclass(frozen=True)
class Reply:
    text: str  # the answer, or the log-odds of a yes or no call ('' if the call failed)
    logprobs: dict[str, float] | None = None  # yes or no call: log P(yes) and log P(no)


@dataclass(frozen=True)
class Retry:
    attempts: int = 12  # rate limits: waits that grow up to 120 s
    errors: int = 3  # other errors (e.g. a dropped connection) end the call


RETRY = Retry()
ANSWER_WORDS = {"yes": ("yes", "Yes", "YES"), "no": ("no", "No", "NO")}


@functools.cache
def answer_token_ids(model: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Ids of every single-token form of "yes" and of "no" (with and without a leading space) in
    the tokenizer of `model`; vLLM returns their exact log-probabilities (logprob_token_ids), also
    when they are not among the most probable tokens."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)  # Kimi: custom tokenizer

    def ids(forms: tuple[str, ...]) -> tuple[int, ...]:
        found = {t[0] for f in forms for t in (tok.encode(f, add_special_tokens=False),
                                              tok.encode(" " + f, add_special_tokens=False))
                 if len(t) == 1}
        return tuple(sorted(found))

    return ids(ANSWER_WORDS["yes"]), ids(ANSWER_WORDS["no"])


def client(reader: Reader, api: Api | None):
    from openai import AsyncOpenAI

    if reader.base_url is None:
        assert api is not None, f"{reader.model} needs the remote API (NLA_API_BASE)"
        return AsyncOpenAI(base_url=api.base_url, api_key=api.key, max_retries=2, timeout=180)
    return AsyncOpenAI(base_url=reader.base_url, api_key="local", max_retries=2, timeout=600)


def request(call: Call) -> dict:
    """Arguments of the chat completion: one answer token with the exact log-probabilities of yes
    and no for a yes or no call, free text otherwise."""
    reader = BY_MODEL[call.model]
    room = REASONING_TOKENS if reader.reasons else 0
    body = dict(reader.extra_body)
    if call.yes_no:
        yes, no = answer_token_ids(call.model)
        body["logprob_token_ids"] = [*yes, *no]
    messages = [*([{"role": "system", "content": call.system}] if call.system else []),
                {"role": "user", "content": call.user}]
    return {"model": call.model, "temperature": 0, "messages": messages,
            "max_tokens": room + (1 if call.yes_no else call.max_tokens),
            "extra_body": body or None, **({"logprobs": True} if call.yes_no else {})}


def reply_of(call: Call, response) -> Reply:
    if call.yes_no:
        top = answer_token(response.choices[0].logprobs.content, BY_MODEL[call.model].reasons)
        return Reply(log_odds(top), answer_logprobs(top))
    return Reply((response.choices[0].message.content or "").strip())


async def _ask(api, sem: asyncio.Semaphore, call: Call) -> Reply:
    """The reply, or an empty one if the call keeps failing (RETRY)."""
    from openai import APIError, RateLimitError

    failed = 0
    async with sem:
        for attempt in range(RETRY.attempts):
            try:
                return reply_of(call, await api.chat.completions.create(**request(call)))
            except RateLimitError:
                await asyncio.sleep(min(120, 2 ** attempt))
            except APIError:
                failed += 1
                if failed == RETRY.errors:
                    break
                await asyncio.sleep(2)
        return Reply("")


def answer_token(tokens, reasons: bool):
    """Candidates of the token that answers yes or no: the first generated token, or for a reader
    that reasons, the last 'yes' or 'no' token, which follows its reasoning."""
    if not reasons:
        return tokens[0].top_logprobs
    answers = [t for t in tokens if t.token.strip().lower() in ("yes", "no")]
    return answers[-1].top_logprobs if answers else []


def log_odds(top) -> str:
    """log P(yes) - log P(no) at the answer token, summed over the written forms of each word, at
    full precision ('' if a word is missing). It gives no ties when a reader is almost certain."""
    lp = answer_logprobs(top)
    return "" if lp is None else repr(lp["yes"] - lp["no"])


def answer_logprobs(top) -> dict[str, float] | None:
    """log P(yes) and log P(no) at the answer token, each summed over the written forms of its
    word (None if a word is missing)."""
    mass: dict[str, list[float]] = {"yes": [], "no": []}
    for t in top:
        word = t.token.strip().lower()
        if word in mass:
            mass[word].append(t.logprob)
    if not mass["yes"] or not mass["no"]:
        return None
    return {word: logsumexp(xs) for word, xs in mass.items()}


def logsumexp(xs: Sequence[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def ask_stream(calls: Sequence[Call], sink: Callable[[int, Reply], None],
               api: Api | None) -> None:
    """Ask every call; `sink(index, reply)` runs as each reply arrives."""

    async def main() -> None:
        used = {BY_MODEL[c.model] for c in calls}
        apis = {r.model: client(r, api) for r in used}
        remote = api.in_flight if api and api.in_flight else 0
        sems = {r.model: asyncio.Semaphore(remote if remote and r.base_url is None
                                           else r.in_flight) for r in used}

        async def one(i: int, call: Call) -> None:
            sink(i, await _ask(apis[call.model], sems[call.model], call))

        await asyncio.gather(*(one(i, c) for i, c in enumerate(calls)))
        await asyncio.gather(*(a.close() for a in apis.values()))

    asyncio.run(main())
