"""Explain the winning model with its most predictive terms."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CLASS_NAMES


def term_importance_rows(model, top_n: int = 12) -> list[dict]:
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["clf"]
    names = vectorizer.get_feature_names_out()
    if hasattr(classifier, "coef_"):
        weights = classifier.coef_
        if weights.shape[0] == 1:
            weights = weights[0]
    elif hasattr(classifier, "feature_log_prob_"):
        weights = classifier.feature_log_prob_
    else:
        return []
    rows = []
    for row, label in enumerate(model.classes_):
        class_weight = weights[row] if weights.ndim > 1 else weights
        order = class_weight.argsort()[::-1][:top_n]
        for rank, index in enumerate(order, start=1):
            rows.append(
                {
                    "label": int(label),
                    "class_name": CLASS_NAMES.get(int(label), str(label)),
                    "rank": rank,
                    "term": str(names[index]),
                    "weight": round(float(class_weight[index]), 5),
                }
            )
    return rows


def save_term_importance(model, path: str | Path, top_n: int = 12) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = term_importance_rows(model, top_n)
    pd.DataFrame(rows).to_csv(output, index=False)
    return output
