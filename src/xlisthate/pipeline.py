from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.progress import track

from xlisthate.config import PipelineConfig
from xlisthate.datasets.loader import DatasetLoader, balanced_sample, stratified_sample
from xlisthate.inference import ChecklistInferencer
from xlisthate.llm import JsonCache, OllamaClient, OpenRouterClient
from xlisthate.metrics import evaluate
from xlisthate.tree import FixedChecklistTree


class Pipeline:
    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.console = Console()
        self.model_slug = cfg.model.replace("/", "__").replace(":", "__").replace(" ", "_")
        self.run_output_dir = self.cfg.output_dir / self.model_slug
        self.run_output_dir.mkdir(parents=True, exist_ok=True)

    def _build_client(self):
        if self.cfg.provider == "ollama":
            return OllamaClient(base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
        if self.cfg.provider == "openrouter":
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise RuntimeError("OPENROUTER_API_KEY is required for provider=openrouter")
            return OpenRouterClient(api_key=api_key)
        raise ValueError(f"Unsupported provider: {self.cfg.provider}")

    def run(self) -> dict[str, dict[str, float]]:
        client = self._build_client()
        cache = JsonCache(self.cfg.cache_path)
        inferencer = ChecklistInferencer(client=client, model=self.cfg.model, cache=cache, console=self.console)
        tree = FixedChecklistTree.from_yaml(self.cfg.tree_path)

        all_frames: list[pd.DataFrame] = []
        metrics_by_dataset: dict[str, dict[str, float]] = {}

        for dcfg in track(self.cfg.datasets, description="[green]Datasets[/green]"):
            batch = DatasetLoader.load(dcfg)
            self.console.print(f"[bold]Loaded {dcfg.name}[/bold]: {len(batch.frame)} rows")
            sampled = self._sample(batch.frame)
            self.console.print(f"[bold]Sampled {dcfg.name}[/bold]: {len(sampled)} rows")
            checklisted = inferencer.run(sampled, dataset_name=dcfg.name, show_progress=True)

            probs = []
            preds = []
            paths = []
            for _, row in checklisted.iterrows():
                features = {f"q{i}": int(row[f"q{i}"]) for i in range(1, 11)}
                result = tree.predict_one(features)
                probs.append(result.probability)
                preds.append(result.prediction)
                paths.append(" -> ".join(result.path))

            checklisted["tree_probability"] = probs
            checklisted["tree_prediction"] = preds
            checklisted["tree_path"] = paths

            out_file = self.run_output_dir / f"{dcfg.name}_{self.model_slug}_sampled_predictions.parquet"
            checklisted.to_parquet(out_file, index=False)
            csv_cols = ["text"] + [f"q{i}" for i in range(1, 11)] + ["tree_probability", "tree_prediction", "label"]
            checklisted[csv_cols].to_csv(
                self.run_output_dir / f"{dcfg.name}_{self.model_slug}_inference_outputs.csv",
                index=False,
            )
            all_frames.append(checklisted)

            metrics_by_dataset[dcfg.name] = evaluate(checklisted)

        combined = pd.concat(all_frames, ignore_index=True)
        metrics_by_dataset["overall"] = evaluate(combined)
        metrics_by_dataset["model"] = {"name": self.cfg.model}

        (self.run_output_dir / f"{self.model_slug}_metrics.json").write_text(json.dumps(metrics_by_dataset, indent=2))
        combined.to_parquet(self.run_output_dir / f"{self.model_slug}_combined_predictions.parquet", index=False)
        return metrics_by_dataset

    def run_inference_only(self, preprocessed_dir: Path | None = None) -> dict[str, dict[str, float]]:
        client = self._build_client()
        cache = JsonCache(self.cfg.cache_path)
        inferencer = ChecklistInferencer(client=client, model=self.cfg.model, cache=cache, console=self.console)
        tree = FixedChecklistTree.from_yaml(self.cfg.tree_path)

        src_dir = preprocessed_dir or (self.cfg.output_dir / "preprocessed")
        all_frames: list[pd.DataFrame] = []
        metrics_by_dataset: dict[str, dict[str, float]] = {}

        for dcfg in track(self.cfg.datasets, description="[green]Inference datasets[/green]"):
            in_file = src_dir / f"{dcfg.name}_preprocessed_sample.parquet"
            if not in_file.exists():
                raise FileNotFoundError(f"Missing preprocessed file: {in_file}")
            sampled = pd.read_parquet(in_file)
            self.console.print(f"[bold]Loaded preprocessed {dcfg.name}[/bold]: {len(sampled)} rows")
            checklisted = inferencer.run(sampled, dataset_name=dcfg.name, show_progress=True)

            probs = []
            preds = []
            paths = []
            for _, row in checklisted.iterrows():
                features = {f"q{i}": int(row[f"q{i}"]) for i in range(1, 11)}
                result = tree.predict_one(features)
                probs.append(result.probability)
                preds.append(result.prediction)
                paths.append(" -> ".join(result.path))

            checklisted["tree_probability"] = probs
            checklisted["tree_prediction"] = preds
            checklisted["tree_path"] = paths

            out_file = self.run_output_dir / f"{dcfg.name}_{self.model_slug}_sampled_predictions.parquet"
            checklisted.to_parquet(out_file, index=False)
            csv_cols = ["text"] + [f"q{i}" for i in range(1, 11)] + ["tree_probability", "tree_prediction", "label"]
            checklisted[csv_cols].to_csv(
                self.run_output_dir / f"{dcfg.name}_{self.model_slug}_inference_outputs.csv",
                index=False,
            )
            all_frames.append(checklisted)
            metrics_by_dataset[dcfg.name] = evaluate(checklisted)

        combined = pd.concat(all_frames, ignore_index=True)
        metrics_by_dataset["overall"] = evaluate(combined)
        metrics_by_dataset["model"] = {"name": self.cfg.model}
        (self.run_output_dir / f"{self.model_slug}_metrics.json").write_text(json.dumps(metrics_by_dataset, indent=2))
        combined.to_parquet(self.run_output_dir / f"{self.model_slug}_combined_predictions.parquet", index=False)
        return metrics_by_dataset

    def export_from_cache(self, preprocessed_dir: Path | None = None) -> dict[str, dict[str, float]]:
        cache = JsonCache(self.cfg.cache_path)
        tree = FixedChecklistTree.from_yaml(self.cfg.tree_path)
        src_dir = preprocessed_dir or (self.cfg.output_dir / "preprocessed")

        all_frames: list[pd.DataFrame] = []
        metrics_by_dataset: dict[str, dict[str, float]] = {}

        for dcfg in track(self.cfg.datasets, description="[green]Export from cache[/green]"):
            in_file = src_dir / f"{dcfg.name}_preprocessed_sample.parquet"
            if not in_file.exists():
                raise FileNotFoundError(f"Missing preprocessed file: {in_file}")
            frame = pd.read_parquet(in_file).copy()
            self.console.print(f"[bold]Loaded preprocessed {dcfg.name}[/bold]: {len(frame)} rows")

            missing = 0
            for qn in range(1, 11):
                qkey = f"q{qn}"
                values: list[int] = []
                for text in frame["text"].astype(str):
                    k = cache.key(self.cfg.model, qkey, text)
                    v = cache.get(k)
                    if v is None:
                        missing += 1
                        values.append(-1)
                    else:
                        values.append(int(v))
                frame[qkey] = values

            if missing > 0:
                raise RuntimeError(
                    f"Cache is incomplete for dataset '{dcfg.name}'. Missing {missing} checklist values. "
                    "Run inference first or complete cache for this model."
                )

            probs = []
            preds = []
            paths = []
            for _, row in frame.iterrows():
                features = {f"q{i}": int(row[f"q{i}"]) for i in range(1, 11)}
                result = tree.predict_one(features)
                probs.append(result.probability)
                preds.append(result.prediction)
                paths.append(" -> ".join(result.path))

            frame["tree_probability"] = probs
            frame["tree_prediction"] = preds
            frame["tree_path"] = paths

            out_file = self.run_output_dir / f"{dcfg.name}_{self.model_slug}_sampled_predictions.parquet"
            frame.to_parquet(out_file, index=False)
            csv_cols = ["text"] + [f"q{i}" for i in range(1, 11)] + ["tree_probability", "tree_prediction", "label"]
            frame[csv_cols].to_csv(
                self.run_output_dir / f"{dcfg.name}_{self.model_slug}_inference_outputs.csv",
                index=False,
            )
            all_frames.append(frame)
            metrics_by_dataset[dcfg.name] = evaluate(frame)

        combined = pd.concat(all_frames, ignore_index=True)
        metrics_by_dataset["overall"] = evaluate(combined)
        metrics_by_dataset["model"] = {"name": self.cfg.model}
        (self.run_output_dir / f"{self.model_slug}_metrics.json").write_text(json.dumps(metrics_by_dataset, indent=2))
        combined.to_parquet(self.run_output_dir / f"{self.model_slug}_combined_predictions.parquet", index=False)
        return metrics_by_dataset

    def preprocess_only(self) -> dict[str, dict[str, int]]:
        preprocess_dir = self.cfg.output_dir / "preprocessed"
        preprocess_dir.mkdir(parents=True, exist_ok=True)

        summary: dict[str, dict[str, int]] = {}
        all_samples: list[pd.DataFrame] = []

        for dcfg in track(self.cfg.datasets, description="[green]Preprocess datasets[/green]"):
            batch = DatasetLoader.load(dcfg)
            self.console.print(f"[bold]Loaded {dcfg.name}[/bold]: {len(batch.frame)} rows")
            sampled = self._sample(batch.frame)
            self.console.print(f"[bold]Sampled {dcfg.name}[/bold]: {len(sampled)} rows")
            sampled = sampled.copy()
            sampled["sample_seed"] = self.cfg.seed
            sampled["sample_size_target"] = self.cfg.sample_size
            # raw_label may contain nested dict/array structures (e.g., HateXplain)
            # that are not schema-compatible across datasets in a single parquet file.
            sampled_export = sampled.drop(columns=["raw_label"], errors="ignore")

            out_file = preprocess_dir / f"{dcfg.name}_preprocessed_sample.parquet"
            sampled_export.to_parquet(out_file, index=False)
            all_samples.append(sampled_export)

            label_counts = sampled["label"].value_counts().to_dict()
            summary[dcfg.name] = {
                "total_rows": int(len(batch.frame)),
                "sampled_rows": int(len(sampled)),
                "label_0": int(label_counts.get(0, 0)),
                "label_1": int(label_counts.get(1, 0)),
            }

        if all_samples:
            combined = pd.concat(all_samples, ignore_index=True)
            combined.to_parquet(preprocess_dir / "combined_preprocessed_sample.parquet", index=False)

        (preprocess_dir / "preprocess_summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    def _sample(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.cfg.sample_per_label is not None:
            return balanced_sample(frame, per_label=int(self.cfg.sample_per_label), seed=self.cfg.seed)
        return stratified_sample(frame, n=self.cfg.sample_size, seed=self.cfg.seed)
