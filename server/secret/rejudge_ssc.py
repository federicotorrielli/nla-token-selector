"""Scores that the authors' SSC test left empty (the judge call failed, e.g. API 503) are judged
again with their own judge function; then their summary (mean score) is printed.

    python rejudge_ssc.py <csv> <judge model>
"""

import csv
import sys
import time

import openai

sys.path[:0] = ["/work/dfm/esk", "/work/dfm/esk/ssc"]
from evaluate_internalization_ssc import evaluate_constraint_following  # noqa: E402

path, model = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(path, encoding="utf-8")))
client = openai.OpenAI()
empty = [r for r in rows if r["score"] in ("", "None")]
for r in empty:
    for wait in (0, 5, 20, 60, 120):
        time.sleep(wait)
        score = evaluate_constraint_following(client, r["response"], r["constraint"], model)
        if score is not None:
            r["score"] = score
            break
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["prompt", "constraint", "response", "score"])
    w.writeheader()
    w.writerows(rows)
scores = [int(r["score"]) for r in rows if r["score"] not in ("", "None")]
print(f"Mean score: {sum(scores) / len(scores):.2f} (n={len(scores)}, rejudged {len(empty)}, "
      f"still empty {len(rows) - len(scores)})")
