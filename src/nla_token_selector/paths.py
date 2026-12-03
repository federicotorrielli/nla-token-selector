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
    def models(self) -> Path:  # converted models, e.g. text-only Qwen3.6-27B (checks.py text)
        return self.work / "models"

    @property
    def adapters(self) -> Path:  # adapters converted for transformers 5
        return self.work / "adapters"

    @property
    def easynla(self) -> Path:  # clone of github.com/asherps/EasyNLA (checks.py easynla)
        return self.work / "EasyNLA"

    def local_model(self, name: str | None) -> str | None:
        """Path of a converted model kept under `models`, or None."""
        return str(self.models / name) if name else None
