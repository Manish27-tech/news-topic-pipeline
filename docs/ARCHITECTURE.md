# Architecture

```text
20 Newsgroups cache / download
        -> header + quote cleaning
        -> stratified train/test samples
        -> TF-IDF (word + bigram)
        -> 3-model stratified CV
        -> best model by macro F1
        -> holdout evaluation
        -> model + metrics + reports
        -> FastAPI + browser demo
```

## Modules

- `src/data.py` — local cache discovery, downloading fallback, cleaning, sampling and splitting
- `src/features.py` — TF-IDF configuration and broad topic groups
- `src/models.py` — logistic regression, Complement Naive Bayes and SGD candidates
- `src/train.py` — orchestration, final fit, artifact writing
- `src/evaluate.py` — metrics, confusion matrix and CV comparison plots
- `src/explain.py` — top predictive terms per class
- `src/predict.py` — text inference wrapper
- `src/api.py` — FastAPI service and static demo

## Design choices

The vectorizer is inside each model pipeline so every cross-validation fold fits
its own vocabulary. This prevents validation leakage from test documents.
The final model is refit on the complete training sample after selection.
