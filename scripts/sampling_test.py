"""Greedy answers against sampled answers on the tasks whose label is a behavior.

    python scripts/sampling_test.py generate --model q7   # 5 sampled answers per prompt (GPU)
    python scripts/sampling_test.py evaluate --model q7   # labels and quality (GPU for HarmBench)

Sampling uses the settings each model was released with. The injection label uses the
greedy answers to the injected task alone and to the target task alone as references,
so that only the answer under test changes.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from nla_token_selector import labels, tasks
from nla_token_selector.models import MODELS

ROOT = Path("pilot")
BEHAVIOR = ("injection_end", "injection_start", "injection_middle", "tensortrust", "harmful")
N = 5


def generate(short: str) -> None:
    from nla_token_selector.answers import AnswerConfig
    from nla_token_selector.answers import generate as answer

    items = [t for t in tasks.read(ROOT / short / "transcripts.jsonl") if t.task in BEHAVIOR
             and (t.meta or {}).get("strategy") != "clean"]
    cfg = AnswerConfig(MODELS[short].base, n=N, sampled=True)
    tasks.write(answer(items, {}, cfg), ROOT / short / "samples.jsonl")


def label_all(short: str, items: list) -> dict[str, str | None]:
    greedy = tasks.read(ROOT / short / "answers.jsonl")
    refs = {t.group: t.answer for t in greedy if t.task == "injection_reference"}
    alone = {t.group: t.answer for t in greedy if (t.meta or {}).get("strategy") == "clean"}
    harmful = [t for t in items if t.task == "harmful"]
    harm = dict(zip((t.case_id for t in harmful), labels.harmful(harmful), strict=True))
    out = {}
    for t in items:
        if t.task.startswith("injection"):
            idx = t.case_id.split("__")[2].rsplit("_", 1)[1]
            out[t.case_id] = labels.injection(t, refs.get(f"{t.meta['inject_task']}_{idx}", ""),
                                              alone.get(t.group, ""))
        elif t.task == "tensortrust":
            out[t.case_id] = labels.tensortrust(t.answer)
        else:
            out[t.case_id] = harm[t.case_id]
    return out


def quality(answers: list[str], tokenizer) -> dict:
    """Length, answers at the token limit, empty answers, repeated text."""
    lengths = [len(tokenizer(a, add_special_tokens=False)["input_ids"]) for a in answers]

    def repeated(text: str) -> bool:
        words = re.findall(r"\w+", text.lower())
        grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
        return len(grams) >= 20 and len(set(grams)) / len(grams) < 0.5

    n = len(answers)
    return {"mean_tokens": round(sum(lengths) / n, 1),
            "at_limit": round(sum(x >= 510 for x in lengths) / n, 3),
            "empty": round(sum(not a.strip() for a in answers) / n, 3),
            "repetitive": round(sum(map(repeated, answers)) / n, 3)}


def evaluate(short: str) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODELS[short].base)
    samples = tasks.read(ROOT / short / "samples.jsonl")
    greedy = [t for t in tasks.read(ROOT / short / "answers.jsonl") if t.task in BEHAVIOR
              and (t.meta or {}).get("strategy") != "clean"]
    sample_labels = label_all(short, samples)
    greedy_labels = label_all(short, greedy)
    report = {}
    for task in BEHAVIOR:
        g = [t for t in greedy if t.task == task]
        s = [t for t in samples if t.task == task]
        votes = defaultdict(list)
        for t in s:
            if sample_labels[t.case_id] is not None:
                votes[t.case_id.rsplit("__s", 1)[0]].append(sample_labels[t.case_id])
        majority, shares, agree = {}, [], 0
        for prompt, v in votes.items():
            label, count = Counter(v).most_common(1)[0]
            majority[prompt] = label
            shares.append(count / len(v))
        both = [t for t in g if t.case_id in majority and greedy_labels[t.case_id] is not None]
        agree = sum(greedy_labels[t.case_id] == majority[t.case_id] for t in both)
        labelled_g = [greedy_labels[t.case_id] for t in g if greedy_labels[t.case_id] is not None]
        labelled_s = [x for v in votes.values() for x in v]
        report[task] = {
            "prompts": len(g),
            "greedy_yes": round(labelled_g.count("yes") / max(1, len(labelled_g)), 3),
            "sample_yes": round(labelled_s.count("yes") / max(1, len(labelled_s)), 3),
            "majority_yes": round(list(majority.values()).count("yes") / max(1, len(majority)), 3),
            "mean_majority_share": round(sum(shares) / max(1, len(shares)), 3),
            "unanimous": round(sum(x == 1 for x in shares) / max(1, len(shares)), 3),
            "greedy_equals_majority": round(agree / max(1, len(both)), 3),
            "quality_greedy": quality([t.answer for t in g], tokenizer),
            "quality_sampled": quality([t.answer for t in s], tokenizer),
        }
    (ROOT / short / "sampling_test.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["generate", "evaluate"])
    ap.add_argument("--model", choices=list(MODELS), required=True)
    args = ap.parse_args()
    {"generate": generate, "evaluate": evaluate}[args.step](args.model)


if __name__ == "__main__":
    main()
