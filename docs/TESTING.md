# Testing

```bash
python -m pytest
ruff check src tests scripts
python scripts/check_project.py
```

## Coverage

- Header, quote and footer cleaning
- Stratified split and dataset summaries
- TF-IDF word and bigram features
- Class-term importance
- Model registry and cross-validation
- Holdout metrics and top-k scoring
- Inference and empty-text validation
- FastAPI health, classes, examples, prediction and batch endpoints
- CLI argument parsing
- JSON and seed utilities
- A complete miniature training run

Tests use a deterministic synthetic corpus shaped like the real dataset, so they
do not download data or require a trained production artifact.
