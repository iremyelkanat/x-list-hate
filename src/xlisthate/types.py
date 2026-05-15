from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChecklistQuestion:
    key: str
    title: str
    prompt: str
    rationale: str
