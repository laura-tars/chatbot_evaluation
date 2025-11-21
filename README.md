# Chatbot Evaluation

A small repository for evaluating chatbot responses across datasets and metrics. This project organizes prompts, model outputs, and evaluation scripts to enable reproducible assessments of conversational agents.

## Goals
- Provide a reproducible evaluation pipeline for chatbot outputs.
- Track metrics (automatic and human) across experiments.
- Make it easy to add models, datasets, and new metrics.

## Quickstart

Prerequisites
- Python 3.8+
- pip

Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run evaluation (example)
```bash
# generate or place model outputs in ./outputs and datasets in ./data
python -m eval.run --config configs/default.yaml
```

## Project layout
- data/           — datasets and ground-truth references
- outputs/        — model-generated outputs (per-experiment)
- eval/           — evaluation scripts and metric implementations
- configs/        — experiment configuration files
- notebooks/      — analysis and plotting notebooks
- README.md       — this file

## Datasets
Place datasets in data/ as JSONL or CSV. Each record should include:
- id
- prompt
- reference (optional)

Example JSONL record:
{"id": "1", "prompt": "Hello", "reference": "Hi there!"}

## Evaluation protocol
- Automatic metrics: BLEU, ROUGE, METEOR (configurable)
- Task-specific metrics: intent accuracy, slot F1 (if applicable)
- Human evaluation: provide CSV/JSONL with rater judgments (columns: id, rater, score, comment)

Reproduce an evaluation:
1. Ensure outputs for a model are in outputs/<model>/
2. Update configs/<experiment>.yaml with dataset, model path, and metrics
3. Run the eval script and view results in outputs/<model>/results/

## Metrics
- Report both aggregate (mean, median) and per-example scores.
- Include confidence intervals or bootstrapped standard errors when possible.
- Save full per-example metrics for error analysis.

## Contribution
- Add new metrics under eval/metrics and include tests.
- Add datasets to data/ with a README describing format and source.
- Open a pull request with a clear description and tests where applicable.

## Testing
Run unit tests:
```bash
pytest
```

## Reproducibility
- Pin dependencies in requirements.txt.
- Commit config files used for experiments.
- Save random seeds and environment details in experiment outputs.

## License
Specify the license used for this repository (e.g., MIT). Update LICENSE file accordingly.

## Contact
For questions or contributions, open an issue or PR in this repository.
