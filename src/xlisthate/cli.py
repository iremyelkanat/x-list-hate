from __future__ import annotations

from pathlib import Path

import typer
from rich import print

from xlisthate.config import load_config
from xlisthate.pipeline import Pipeline

app = typer.Typer(add_completion=False)


@app.command()
def run(config: Path = typer.Option(..., exists=True, dir_okay=False, file_okay=True)) -> None:
    cfg = load_config(config)
    metrics = Pipeline(cfg).run()
    print("[bold green]Run complete.[/bold green]")
    for name, vals in metrics.items():
        if name == "model":
            continue
        print(
            f"- {name}: AUC={vals['auc']:.4f}, ACC={vals['accuracy']:.4f}, "
            f"F1_macro={vals['f1_macro']:.4f}, n={vals['n']}"
        )


@app.command()
def preprocess(config: Path = typer.Option(..., exists=True, dir_okay=False, file_okay=True)) -> None:
    cfg = load_config(config)
    summary = Pipeline(cfg).preprocess_only()
    print("[bold green]Preprocessing complete.[/bold green]")
    for name, vals in summary.items():
        print(
            f"- {name}: total={vals['total_rows']} sampled={vals['sampled_rows']} "
            f"label_0={vals['label_0']} label_1={vals['label_1']}"
        )


@app.command("infer")
def infer_only(
    config: Path = typer.Option(..., exists=True, dir_okay=False, file_okay=True),
    preprocessed_dir: Path | None = typer.Option(None, exists=False),
) -> None:
    cfg = load_config(config)
    metrics = Pipeline(cfg).run_inference_only(preprocessed_dir=preprocessed_dir)
    print("[bold green]Inference complete.[/bold green]")
    for name, vals in metrics.items():
        if name == "model":
            continue
        print(
            f"- {name}: AUC={vals['auc']:.4f}, ACC={vals['accuracy']:.4f}, "
            f"F1_macro={vals['f1_macro']:.4f}, n={vals['n']}"
        )


@app.command("export-cache")
def export_cache_only(
    config: Path = typer.Option(..., exists=True, dir_okay=False, file_okay=True),
    preprocessed_dir: Path | None = typer.Option(None, exists=False),
) -> None:
    cfg = load_config(config)
    metrics = Pipeline(cfg).export_from_cache(preprocessed_dir=preprocessed_dir)
    print("[bold green]Cache export complete.[/bold green]")
    for name, vals in metrics.items():
        if name == "model":
            continue
        print(
            f"- {name}: AUC={vals['auc']:.4f}, ACC={vals['accuracy']:.4f}, "
            f"F1_macro={vals['f1_macro']:.4f}, n={vals['n']}"
        )


if __name__ == "__main__":
    app()
