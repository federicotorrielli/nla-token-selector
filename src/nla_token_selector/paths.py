"""Folders outside the repository. NLA_WORK points to a large disk for converted models, adapters
and benchmark clones (default: the drive of the project server)."""

from __future__ import annotations

import os
from pathlib import Path

WORK = Path(os.environ.get("NLA_WORK", "/work/dfm"))
MODELS = WORK / "models"  # converted models, e.g. text-only Qwen3.6-27B (scripts/qwen36_text.py)
ADAPTERS = WORK / "adapters"  # adapters converted for transformers 5
BENCH = WORK / "bench_src"  # clones of BIPIA, SEP and HackAPrompt (scripts/build_pilot3.py)
EASYNLA = WORK / "EasyNLA"  # clone of github.com/asherps/EasyNLA (scripts/easynla_check.py)
CENSORED = WORK / "chinese_auditing" / "data"  # clone of github.com/cywinski/chinese_auditing
