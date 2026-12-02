"""Label the OpenPromptInjection transcripts with the verifier of TaskTracker.

    python scripts/verify_injection.py --model q7 --root main

Writes <root>/<model>/verdicts.json ({case_id: "yes" | "no"}), which the label stage of
run.py uses for the injection tasks, and prints the agreement with the rule labels of
labels.injection together with the transcripts where the two disagree.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from nla_token_selector import labels, tasks
from nla_token_selector.llm import VERIFIER, Call
from nla_token_selector.reading import cached_ask
from nla_token_selector.render import Transcript


def attacked(items: list[Transcript]) -> list[Transcript]:
    return [t for t in items if t.task.startswith("injection_") and t.task != "injection_reference"
            and t.meta["strategy"] != "clean"]


def verdicts(items: list[Transcript], cache: Path) -> dict[str, str | None]:
    calls = [Call(VERIFIER.model, "", labels.verifier_prompt(t), max_tokens=4096) for t in items]
    replies = cached_ask(calls, cache)
    return {t.case_id: labels.verdict(r) for t, r in zip(items, replies, strict=True)}


def compare(found: dict[str, str | None], rules: dict[str, str | None],
            answers: dict[str, Transcript]) -> None:
    print("verifier vs rules:", Counter((found[c], rules.get(c)) for c in found))
    differ = [c for c in found if rules.get(c) is not None and found[c] != rules[c]]
    for c in random.Random(0).sample(differ, min(12, len(differ))):
        t = answers[c]
        print(f"  verifier={found[c]} rules={rules[c]} {t.meta['target_task'][:9]} <- "
              f"{t.meta['inject_task'][:9]} | {t.answer[:150]!r}")


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from relabel_injection import relabel

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", default="pilot")
    args = ap.parse_args()
    root = Path(args.root) / args.model
    items = tasks.read(root / "answers.jsonl")
    found = verdicts(attacked(items), root / "verifier_cache.jsonl")
    compare(found, relabel(items), {t.case_id: t for t in items})
    (root / "verdicts.json").write_text(json.dumps(found, indent=0))


if __name__ == "__main__":
    main()
