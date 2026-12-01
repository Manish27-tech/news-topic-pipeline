"""End-to-end training, selection, evaluation and artifact writing."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone

from .config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DEFAULT_CV_FOLDS,
    DEFAULT_TEST_SAMPLE,
    DEFAULT_TRAIN_SAMPLE,
    METADATA_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
)
from .data import dataset_summary, load_train_test, split_newsgroups
from .evaluate import evaluate_model, save_confusion_matrix, save_cv_comparison
from .explain import save_term_importance
from .models import build_models, cross_validate_models, select_best_model
from .utils import save_json, timer


def train_pipeline(
    documents: list[str] | None = None,
    labels: np.ndarray | None = None,
    test_documents: list[str] | None = None,
    test_labels: np.ndarray | None = None,
    train_sample_size: int = DEFAULT_TRAIN_SAMPLE,
    test_sample_size: int = DEFAULT_TEST_SAMPLE,
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = RANDOM_STATE,
    data_home: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    run_importance: bool = True,
) -> dict:
    artifacts_path = Path(artifacts_dir or ARTIFACTS_DIR)
    reports_path = Path(reports_dir or REPORTS_DIR)
    artifacts_path.mkdir(parents=True, exist_ok=True)
    reports_path.mkdir(parents=True, exist_ok=True)

    if documents is None or labels is None:
        print("Loading 20 Newsgroups sample...")
        train_docs, train_labels, test_docs, test_labels = load_train_test(
            train_sample_size=train_sample_size,
            test_sample_size=test_sample_size,
            data_home=data_home,
            random_state=random_state,
        )
    else:
        train_docs, train_labels = documents, np.asarray(labels)
        if test_documents is None or test_labels is None:
            train_docs, test_docs, train_labels, test_labels = split_newsgroups(
                train_docs, train_labels, test_size=0.2, random_state=random_state
            )
        else:
            test_docs, test_labels = test_documents, np.asarray(test_labels)

    print(f"Training rows: {len(train_docs):,}; test rows: {len(test_docs):,}")
    models = build_models(random_state=random_state)
    with timer("Cross-validation"):
        scores = cross_validate_models(models, train_docs, train_labels, cv_folds, random_state)
    best_name = select_best_model(scores)
    print(f"Best model: {best_name} ({scores[best_name]['macro_f1']:.4f} macro F1)")

    final_model = clone(models[best_name])
    with timer("Final fit"):
        final_model.fit(train_docs, train_labels)
    metrics = evaluate_model(final_model, test_docs, test_labels)
    trained_at = datetime.now(timezone.utc).isoformat()
    summary = dataset_summary(train_docs, train_labels)
    config = {
        "train_sample_size": len(train_docs),
        "test_sample_size": len(test_docs),
        "cv_folds": cv_folds,
        "random_state": random_state,
    }
    metadata = {
        "project": "news-topic-pipeline",
        "best_model": best_name,
        "trained_at": trained_at,
        "train_rows": len(train_docs),
        "test_rows": len(test_docs),
        "class_names": {int(key): value for key, value in CLASS_NAMES.items()},
        "metrics": metrics,
        "cv_scores": scores,
        "dataset_summary": summary,
        "config": config,
    }
    artifact = {
        "model": final_model,
        "best_model": best_name,
        "trained_at": trained_at,
        "train_rows": len(train_docs),
        "test_rows": len(test_docs),
        "class_names": metadata["class_names"],
        "metrics": metrics,
        "config": config,
    }
    model_path = artifacts_path / "model.joblib"
    joblib.dump(artifact, model_path)
    metadata_path = artifacts_path / "metadata.json"
    save_json(metadata, metadata_path)
    if artifacts_path == ARTIFACTS_DIR:
        save_json(metadata, METADATA_PATH)
    save_json(metrics, reports_path / "metrics.json")
    save_json(scores, reports_path / "cv_results.json")
    save_confusion_matrix(
        metrics["confusion_matrix"],
        metrics["labels"],
        reports_path / "confusion_matrix.png",
    )
    save_cv_comparison(scores, reports_path / "cv_comparison.png")
    if run_importance:
        save_term_importance(final_model, reports_path / "topic_terms.csv")
        print(f"Saved top topic terms to {reports_path / 'topic_terms.csv'}")

    print(
        f"Test accuracy: {metrics['accuracy']:.4f} | macro F1: {metrics['macro_f1']:.4f}"
        f" | top-3: {metrics.get('top_3_accuracy', 'n/a')}"
    )
    print(f"Saved model to {model_path}")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the 20 Newsgroups topic classifier")
    parser.add_argument("--train-size", type=int, default=DEFAULT_TRAIN_SAMPLE)
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SAMPLE)
    parser.add_argument("--cv-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument("--no-terms", action="store_true")
    args = parser.parse_args(argv)
    train_pipeline(
        train_sample_size=args.train_size,
        test_sample_size=args.test_size,
        cv_folds=args.cv_folds,
        run_importance=not args.no_terms,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
