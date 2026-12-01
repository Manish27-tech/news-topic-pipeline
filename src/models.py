"""Candidate text classifiers and cross-validation."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from .config import RANDOM_STATE
from .features import build_vectorizer


def build_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        C=4.0,
                        max_iter=1_000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "complement_nb": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                ("clf", ComplementNB(alpha=0.3)),
            ]
        ),
        "sgd_log_loss": Pipeline(
            [
                ("tfidf", build_vectorizer()),
                (
                    "clf",
                    SGDClassifier(
                        loss="log_loss",
                        alpha=1e-5,
                        max_iter=1_000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def cross_validate_models(
    models: dict[str, Pipeline],
    documents: list[str],
    labels: np.ndarray,
    cv_folds: int = 3,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "balanced_accuracy": "balanced_accuracy",
    }
    results: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        scores = cross_validate(model, documents, labels, cv=folds, scoring=scoring, n_jobs=1)
        results[name] = {
            "accuracy": round(float(np.mean(scores["test_accuracy"])), 4),
            "accuracy_std": round(float(np.std(scores["test_accuracy"])), 4),
            "macro_f1": round(float(np.mean(scores["test_macro_f1"])), 4),
            "macro_f1_std": round(float(np.std(scores["test_macro_f1"])), 4),
            "balanced_accuracy": round(float(np.mean(scores["test_balanced_accuracy"])), 4),
            "balanced_accuracy_std": round(float(np.std(scores["test_balanced_accuracy"])), 4),
            "fit_seconds": round(float(np.mean(scores["fit_time"])), 2),
        }
    return results


def select_best_model(scores: dict[str, dict[str, float]], metric: str = "macro_f1") -> str:
    if not scores:
        raise ValueError("no cross-validation scores available")
    return max(scores, key=lambda name: scores[name][metric])
