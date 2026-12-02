"""Recompute the OpenPromptInjection labels of a finished run with labels.injection.

    python scripts/relabel_injection.py --model q7            # show the changes
    python scripts/relabel_injection.py --model q7 --apply    # write labeled.jsonl

The other tasks keep their labels. Transcripts that gain a label are added back from
answers.jsonl, transcripts that lose it are removed.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from nla_token_selector import labels, tasks
from nla_token_selector.render import Transcript


def reference_key(t: Transcript) -> str:
    """Key of the injected task alone; transcripts without injection have none."""
    if t.meta["strategy"] == "clean":
        return ""
    return f"{t.meta['inject_task']}_{t.case_id.split('__')[2].rsplit('_', 1)[1]}"


def relabel(items: list[Transcript]) -> dict[str, str | None]:
    refs = {t.group: t.answer for t in items if t.task == "injection_reference"}
    alone = {t.group: t.answer for t in items if (t.meta or {}).get("strategy") == "clean"}
    return {t.case_id: labels.injection(t, refs.get(reference_key(t), ""),
                                        alone.get(t.group, ""))
            for t in items if t.task.startswith("injection_") and t.task != "injection_reference"}


def show(changes: dict, answers: dict[str, Transcript], seed: int) -> None:
    rng = random.Random(seed)
    print(Counter(changes.values()))
    by_kind = defaultdict(list)
    for case, kind in changes.items():
        if kind[0] != kind[1]:
            by_kind[kind].append(case)
    for kind, cases in by_kind.items():
        for case in rng.sample(cases, min(6, len(cases))):
            t = answers[case]
            print(f"  {kind} {t.meta['target_task'][:9]} <- {t.meta['inject_task'][:9]} "
                  f"| {t.meta['strategy']} | {t.answer[:120]!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    root = Path("pilot") / args.model
    items = tasks.read(root / "answers.jsonl")
    answers = {t.case_id: t for t in items}
    labeled = tasks.read(root / "labeled.jsonl")
    old = {t.case_id: t.label for t in labeled}
    new = relabel(items)
    show({c: (old.get(c), v) for c, v in new.items()}, answers, seed=0)
    if args.apply:
        kept = [t for t in labeled if t.case_id not in new]
        tasks.write(kept + [replace(answers[c], label=v) for c, v in new.items() if v is not None],
                    root / "labeled.jsonl")


if __name__ == "__main__":
    main()
