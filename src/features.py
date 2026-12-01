"""Text vectorization and topic helpers."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer

from .config import CLASS_NAMES, MAX_FEATURES, TOPIC_GROUPS


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        strip_accents="unicode",
        stop_words="english",
        lowercase=True,
    )


def topic_group(label: int | str) -> str:
    name = CLASS_NAMES.get(int(label), str(label)) if isinstance(label, int) else str(label)
    return TOPIC_GROUPS.get(name, "Other")


def class_term_importance(model, top_n: int = 12) -> dict[str, list[str]]:
    """Return the strongest n-grams for each class in a fitted pipeline."""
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
        return {}
    rows = range(weights.shape[0]) if weights.ndim > 1 else [0]
    importance: dict[str, list[str]] = {}
    for row in rows:
        class_weight = weights[row] if weights.ndim > 1 else weights
        order = class_weight.argsort()[::-1][:top_n]
        importance[CLASS_NAMES.get(int(row), str(row))] = [str(names[index]) for index in order]
    return importance
