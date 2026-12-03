"""Folders outside the repository. Entry points build Paths once (Paths.from_env) and pass it on."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_WORK = Path("/work/dfm")  # drive of the project server


@dataclass(frozen=True)
class Paths:
    work: Path  # large disk: converted models, adapters, benchmark clones, temporary files

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Paths:
        return cls(Path(env.get("NLA_WORK", DEFAULT_WORK)))

    @property
    def models(self) -> Path:  # converted models, e.g. text-only Qwen3.6-27B (qwen36_text.py)
        return self.work / "models"

    @property
    def adapters(self) -> Path:  # adapters converted for transformers 5
        return self.work / "adapters"

    @property
    def bench(self) -> Path:  # clones of BIPIA, SEP and HackAPrompt
        return self.work / "bench_src"

    @property
    def easynla(self) -> Path:  # clone of github.com/asherps/EasyNLA (easynla_check.py)
        return self.work / "EasyNLA"

    @property
    def censored(self) -> Path:  # clone of github.com/cywinski/chinese_auditing
        return self.work / "chinese_auditing" / "data"

    def local_model(self, name: str | None) -> str | None:
        """Path of a converted model kept under `models`, or None."""
        return str(self.models / name) if name else None
