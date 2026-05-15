# xList-Hate (Paper-Style Pipeline)

Modular implementation of the paper workflow using:
- checklist prompting (`q1..q10`)
- external LLM providers (`ollama` or `openrouter`)
- fixed decision tree (no training)
- 500-example sampling per dataset

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Configure

1. Copy config:
```bash
cp configs/pipeline.example.yaml configs/pipeline.yaml
```
2. Set provider/model and dataset fields.
3. Encode your exact tree in `configs/fixed_tree.yaml` (or edit `tree_path`).

If using OpenRouter:
```bash
export OPENROUTER_API_KEY=...
```

If using Ollama with non-default endpoint:
```bash
export OLLAMA_BASE_URL=http://localhost:11434
```

## Run

```bash
xlisthate run --config configs/pipeline.yaml
```

## Outputs

- `outputs/<dataset>_sampled_predictions.parquet`
- `outputs/combined_predictions.parquet`
- `outputs/metrics.json`
- `outputs/cache.json` (LLM response cache)

## Notes

- No train/test split: each dataset is stratified-sampled to `sample_size`.
- No baselines.
- No tree training. Predictions use your fixed tree YAML only.
