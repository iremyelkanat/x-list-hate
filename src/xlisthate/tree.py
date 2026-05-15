from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DecisionResult:
    probability: float
    prediction: int
    path: list[str]


class FixedChecklistTree:
    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec

    @classmethod
    def from_yaml(cls, path: Path) -> "FixedChecklistTree":
        return cls(yaml.safe_load(path.read_text()))

    def predict_one(self, features: dict[str, int], threshold: float = 0.5) -> DecisionResult:
        node = self.spec
        path: list[str] = []

        while "leaf" not in node:
            key = node["question"]
            value = int(features[key])
            branch = "yes" if value == 1 else "no"
            path.append(f"{key}={value}")
            if branch in node:
                node = node[branch]
            else:
                # YAML may coerce unquoted yes/no keys into booleans.
                bool_key = True if branch == "yes" else False
                node = node[bool_key]

        prob = float(node["leaf"])
        return DecisionResult(probability=prob, prediction=int(prob >= threshold), path=path)
