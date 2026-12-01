# News Topic Pipeline

End-to-end **multi-class text classification** for the UCI / scikit-learn
**20 Newsgroups** dataset. The pipeline compares three classical NLP models,
selects the best by cross-validated macro F1, evaluates it on a held-out split,
and serves predictions through FastAPI and a browser interface.

## Highlights

- 20-class topic classification over newsgroup posts
- Local cached-data loader with automatic download fallback
- Header, footer and quoted-reply cleaning
- TF-IDF word + bigram features
- Logistic regression, Complement Naive Bayes and SGD log-loss comparison
- Stratified cross-validation and best-model selection
- Accuracy, macro F1, balanced accuracy, log loss, top-3 accuracy and per-class metrics
- Top predictive terms per topic
- Joblib artifact, metadata JSON, confusion matrix and comparison plots
- FastAPI single and batch inference
- Responsive browser prediction demo
- 19+ pytest tests, Ruff, GitHub Actions and Docker

## Quickstart

```bash
python -m pip install -e ".[dev]"
python -m src.train --train-size 6000 --test-size 2000 --cv-folds 3
uvicorn src.api:app --reload
```

Open <http://127.0.0.1:8000>.

## Verified run

A 6,000-document training sample and 2,000-document holdout with 3-fold CV:

- **Best CV macro F1:** 0.7774 (`sgd_log_loss`)
- **Holdout accuracy:** 0.7130
- **Holdout macro F1:** 0.7071
- **Holdout top-3 accuracy:** 0.8680

## Dataset

The project uses `20news-bydate` with 20 topic labels. Training prefers a local
cache at `NEWS_DATA_HOME` or `~/scikit_learn_data/20news_home`; otherwise it
downloads through scikit-learn. See [docs/DATA_CARD.md](docs/DATA_CARD.md).

## Commands

```bash
python -m src.train --train-size 6000 --test-size 2000 --cv-folds 3
python -m src.cli info
python -m src.cli predict --input example.json
python -m src.cli serve --port 8000
python -m pytest
ruff check src tests scripts
```

## Project layout

```text
src/        data, features, models, evaluation, training, inference, API
tests/      deterministic unit and integration tests
scripts/    dataset, pipeline and project checks
web/        browser demo
docs/       architecture, data card, model card, API and deployment guides
```

## Reports

Training writes:

- `artifacts/model.joblib`
- `artifacts/metadata.json`
- `reports/metrics.json`
- `reports/cv_results.json`
- `reports/confusion_matrix.png`
- `reports/cv_comparison.png`
- `reports/topic_terms.csv`

## Docker

```bash
docker compose up --build
```

## License

MIT
