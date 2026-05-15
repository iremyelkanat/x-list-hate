from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from datasets import load_dataset

from xlisthate.config import DatasetConfig


@dataclass
class DatasetBatch:
    name: str
    frame: pd.DataFrame


class DatasetLoader:
    @staticmethod
    def load(cfg: DatasetConfig) -> DatasetBatch:
        try:
            ds = load_dataset(cfg.source)
        except RuntimeError as e:
            msg = str(e)
            if "Dataset scripts are no longer supported" in msg:
                raise RuntimeError(
                    f"Failed to load dataset '{cfg.source}' because the installed 'datasets' "
                    "version does not support script-based datasets. "
                    "Install a compatible version: pip install 'datasets<4.0.0'."
                ) from e
            raise
        if cfg.split:
            frame = ds[cfg.split].to_pandas()
        else:
            split_name = "train" if "train" in ds else list(ds.keys())[0]
            frame = ds[split_name].to_pandas()

        frame = frame[[cfg.text_column, cfg.label_column]].copy()
        frame = frame.rename(columns={cfg.text_column: "text", cfg.label_column: "raw_label"})

        frame["text"] = frame["text"].map(lambda v: _transform_text(v, cfg.text_mode))
        frame["label"] = frame["raw_label"].map(
            lambda v: _transform_label(
                value=v,
                label_mode=cfg.label_mode,
                hate_values=cfg.hate_values,
                label_threshold=cfg.label_threshold,
            )
        )
        frame = frame.dropna(subset=["text", "label"])
        frame["text"] = frame["text"].astype(str).str.strip()
        frame["label"] = frame["label"].astype(int)
        frame["dataset"] = cfg.name
        return DatasetBatch(name=cfg.name, frame=frame)


def _transform_text(value: object, text_mode: str) -> str | None:
    if value is None:
        return None
    if text_mode == "plain":
        return str(value)
    if text_mode == "join_tokens":
        if isinstance(value, np.ndarray):
            return " ".join(str(x) for x in value.tolist())
        if isinstance(value, list):
            return " ".join(str(x) for x in value)
        return str(value)
    raise ValueError(f"Unsupported text_mode: {text_mode}")


def _transform_label(
    value: object,
    label_mode: str,
    hate_values: list[str | int] | None,
    label_threshold: float | None,
) -> int | None:
    if label_mode == "binary_values":
        if hate_values is None:
            raise ValueError("hate_values is required for label_mode=binary_values")
        mapped = {str(v).lower() for v in hate_values}
        return 1 if str(value).lower() in mapped else 0
    if label_mode == "threshold":
        if label_threshold is None:
            raise ValueError("label_threshold is required for label_mode=threshold")
        return 1 if float(value) >= label_threshold else 0
    if label_mode == "hatexplain_majority":
        if not isinstance(value, dict):
            return None
        labels = value.get("label")
        if labels is None:
            return None
        if isinstance(labels, np.ndarray):
            labels = labels.tolist()
        elif not isinstance(labels, list):
            labels = [labels]
        if len(labels) == 0:
            return None
        norm = [str(x).strip().lower() for x in labels]
        hate_aliases = {"hatespeech", "hate", "0"}
        normal_aliases = {"normal", "no", "1"}
        offensive_aliases = {"offensive", "2"}
        hates = sum(1 for x in norm if x in hate_aliases)
        normal = sum(1 for x in norm if x in normal_aliases)
        offensive = sum(1 for x in norm if x in offensive_aliases)
        if offensive > hates and offensive > normal:
            return None
        relevant = [x for x in norm if x in hate_aliases or x in normal_aliases]
        if len(relevant) == 0:
            return None
        hates = sum(1 for x in relevant if x in hate_aliases)
        normal = sum(1 for x in relevant if x in normal_aliases)
        if hates == normal:
            return None
        return 1 if hates > normal else 0
    raise ValueError(f"Unsupported label_mode: {label_mode}")


def stratified_sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(frame) <= n:
        return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    by_label = frame.groupby("label", group_keys=False)
    counts = by_label.size().to_dict()
    total = sum(counts.values())
    per_label = {k: max(1, int(round((v / total) * n))) for k, v in counts.items()}

    sampled_parts = []
    for label, k in per_label.items():
        subset = frame[frame["label"] == label]
        take = min(k, len(subset))
        sampled_parts.append(subset.sample(n=take, random_state=seed))

    sampled = pd.concat(sampled_parts, ignore_index=True)
    if len(sampled) > n:
        sampled = sampled.sample(n=n, random_state=seed)
    elif len(sampled) < n:
        remaining = frame.drop(sampled.index, errors="ignore")
        extra_n = min(n - len(sampled), len(remaining))
        if extra_n > 0:
            sampled = pd.concat([sampled, remaining.sample(n=extra_n, random_state=seed)], ignore_index=True)

    return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def balanced_sample(frame: pd.DataFrame, per_label: int, seed: int) -> pd.DataFrame:
    zero = frame[frame["label"] == 0]
    one = frame[frame["label"] == 1]
    if len(zero) < per_label or len(one) < per_label:
        raise ValueError(
            f"Not enough samples for balanced draw: need {per_label} per label, "
            f"have label_0={len(zero)}, label_1={len(one)}"
        )
    sampled = pd.concat(
        [
            zero.sample(n=per_label, random_state=seed),
            one.sample(n=per_label, random_state=seed),
        ],
        ignore_index=True,
    )
    return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
