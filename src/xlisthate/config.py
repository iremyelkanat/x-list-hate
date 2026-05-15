from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml


Provider = Literal["ollama", "openrouter"]


@dataclass
class DatasetConfig:
    name: str
    source: str
    text_column: str
    label_column: str
    hate_values: list[str | int] | None = None
    text_mode: str = "plain"
    label_mode: str = "binary_values"
    label_threshold: float | None = None
    split: str | None = None


@dataclass
class PipelineConfig:
    provider: Provider
    model: str
    sample_size: int
    sample_per_label: int | None
    seed: int
    datasets: list[DatasetConfig]
    tree_path: Path
    output_dir: Path
    cache_path: Path



def load_config(path: Path) -> PipelineConfig:
    raw = yaml.safe_load(path.read_text())
    datasets = [DatasetConfig(**d) for d in raw["datasets"]]
    return PipelineConfig(
        provider=raw["provider"],
        model=raw["model"],
        sample_size=int(raw.get("sample_size", 500)),
        sample_per_label=raw.get("sample_per_label"),
        seed=int(raw.get("seed", 42)),
        datasets=datasets,
        tree_path=Path(raw["tree_path"]),
        output_dir=Path(raw.get("output_dir", "outputs")),
        cache_path=Path(raw.get("cache_path", "outputs/cache.json")),
    )
