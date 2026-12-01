"""Holdout evaluation and report figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)

from .config import CLASS_NAMES


def evaluate_model(model, documents: list[str], labels: np.ndarray) -> dict:
    probabilities = model.predict_proba(documents)
    predictions = model.predict(documents)
    classes = [int(value) for value in model.classes_]
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=classes, zero_division=0
    )
    per_class = [
        {
            "label": int(label),
            "name": CLASS_NAMES.get(int(label), str(label)),
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "support": int(support[index]),
        }
        for index, label in enumerate(classes)
    ]
    top_k = min(3, len(classes) - 1)
    metrics = {
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "macro_f1": round(float(f1_score(labels, predictions, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(labels, predictions, average="weighted", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(labels, predictions)), 4),
        "log_loss": round(float(log_loss(labels, probabilities, labels=classes)), 4),
        "labels": classes,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=classes).tolist(),
    }
    if top_k >= 2:
        metrics[f"top_{top_k}_accuracy"] = round(
            float(top_k_accuracy_score(labels, probabilities, k=top_k, labels=classes)), 4
        )
    return metrics


def save_confusion_matrix(
    matrix: list[list[int]],
    labels: list[int],
    path: str | Path,
    title: str = "Holdout confusion matrix",
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(matrix)
    names = [CLASS_NAMES.get(int(label), str(label)).replace(".", " ").title() for label in labels]
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(values, cmap="YlGn", aspect="auto")
    ax.set_xticks(range(len(names)), names, rotation=75, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("Predicted topic")
    ax.set_ylabel("Actual topic")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03, label="Documents")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_cv_comparison(scores: dict[str, dict[str, float]], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    names = list(scores)
    metrics = ["accuracy", "macro_f1", "balanced_accuracy"]
    colors = ["#3fb27f", "#f5c76b", "#8fb8ff"]
    width = 0.22
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for offset, (metric, color) in enumerate(zip(metrics, colors, strict=True)):
        values = [scores[name][metric] for name in names]
        bars = ax.bar(positions + offset * width, values, width, label=metric.replace("_", " ").title(), color=color)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)
    ax.set_xticks(positions + width, [name.replace("_", " ").title() for name in names])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Cross-validation model comparison")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output
