"""Download the outputs of the pilots (dataset EvilScript/nla-token-selector-pilots) into the layout that
scripts/run.py and the report scripts read: <root>/<model>/{transcripts,answers,labeled}.jsonl,
labels.json, activations.parquet, explanations.parquet, llm_cache.jsonl, scores.parquet.

    python scripts/fetch_pilots.py                     # everything, about 15 GB
    python scripts/fetch_pilots.py --no-activations    # without activations, a few hundred MB
    python scripts/fetch_pilots.py --only pilot3 pilot5
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO = "EvilScript/nla-token-selector-pilots"


def main() -> None:
    from huggingface_hub import snapshot_download

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--only", nargs="*", help="pilot folders, e.g. pilot2 pilot3")
    ap.add_argument("--no-activations", action="store_true")
    args = ap.parse_args()
    allow = [f"{name}/**" for name in args.only] if args.only else None
    ignore = ["**/activations.parquet"] if args.no_activations else None
    path = snapshot_download(REPO, repo_type="dataset", local_dir=args.out, allow_patterns=allow,
                             ignore_patterns=ignore)
    print(f"pilots in {path}")


if __name__ == "__main__":
    main()
