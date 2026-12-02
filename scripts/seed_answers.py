"""Copy into <root>/<model>/answers.jsonl the answers that another run already made for the
same transcripts (same prompt, same model, greedy decoding), so that no answer is made twice.

    python scripts/seed_answers.py --model q7 --root pilot2 --donor main
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nla_token_selector import tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--donor", required=True)
    args = ap.parse_args()
    target = Path(args.root) / args.model
    donor = Path(args.donor) / args.model / "answers.jsonl"
    wanted = {t.case_id: t for t in tasks.read(target / "transcripts.jsonl")}
    own = tasks.read(target / "answers.jsonl") if (target / "answers.jsonl").exists() else []
    have = {t.case_id for t in own}
    given = [t for t in tasks.read(donor) if t.case_id in wanted and t.case_id not in have] \
        if donor.exists() else []
    tasks.write(own + given, target / "answers.jsonl")
    left = len(wanted) - len(have) - len(given)
    print(f"{len(given)} answers copied from {donor}, {left} to make")


if __name__ == "__main__":
    main()
