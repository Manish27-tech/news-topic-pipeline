"""Load and prepare the 20 Newsgroups dataset."""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split

from .config import CLASS_NAMES, DEFAULT_DATA_HOME, NEWSGROUPS, RANDOM_STATE

QUOTE_LINE = re.compile(r"^\s*>")
FOOTER_MARKERS = ("\n--\n", "\n-- \n", "\n___\n")


def clean_document(text: str) -> str:
    """Remove headers, quoted replies and common signature blocks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\n\n" in normalized:
        _, normalized = normalized.split("\n\n", 1)
    lines = [line for line in normalized.splitlines() if not QUOTE_LINE.match(line)]
    cleaned = "\n".join(lines)
    for marker in FOOTER_MARKERS:
        if marker in cleaned:
            cleaned = cleaned.split(marker, 1)[0]
    return cleaned.strip()


def _find_local_home(data_home: str | Path | None = None) -> Path | None:
    candidates = []
    if data_home is not None:
        candidates.append(Path(data_home))
    if os.environ.get("NEWS_DATA_HOME"):
        candidates.append(Path(os.environ["NEWS_DATA_HOME"]))
    candidates.append(DEFAULT_DATA_HOME)
    candidates.append(Path.home() / "scikit_learn_data" / "20news_home")
    for candidate in candidates:
        if (candidate / "20news-bydate-train").exists():
            return candidate
    return None


def _load_local(subset: str, data_home: Path) -> tuple[list[str], np.ndarray]:
    root = data_home / f"20news-bydate-{subset}"
    documents: list[str] = []
    labels: list[int] = []
    for label, name in enumerate(NEWSGROUPS):
        folder = root / name
        if not folder.exists():
            raise FileNotFoundError(f"missing local Newsgroups folder: {folder}")
        for path in sorted(folder.iterdir()):
            if path.is_file():
                documents.append(clean_document(path.read_text(encoding="utf-8", errors="ignore")))
                labels.append(label)
    if not documents:
        raise ValueError(f"no documents found in {root}")
    return documents, np.asarray(labels, dtype=int)


def _load_downloaded(subset: str, data_home: str | Path | None) -> tuple[list[str], np.ndarray]:
    data = fetch_20newsgroups(
        subset=subset,
        remove=("headers", "footers", "quotes"),
        data_home=data_home,
        random_state=RANDOM_STATE,
    )
    return list(data.data), np.asarray(data.target, dtype=int)


def _stratified_sample(
    documents: list[str],
    labels: np.ndarray,
    sample_size: int | None,
    random_state: int,
) -> tuple[list[str], np.ndarray]:
    if sample_size is None or sample_size >= len(documents):
        return documents, labels
    sampled_documents, _, sampled_labels, _ = train_test_split(
        documents,
        labels,
        train_size=sample_size,
        stratify=labels,
        random_state=random_state,
    )
    return list(sampled_documents), np.asarray(sampled_labels)


def load_dataset(
    subset: str = "train",
    sample_size: int | None = None,
    data_home: str | Path | None = None,
    random_state: int = RANDOM_STATE,
) -> tuple[list[str], np.ndarray]:
    """Load a subset, preferring a local 20 Newsgroups cache."""
    local_home = _find_local_home(data_home)
    if local_home is not None:
        documents, labels = _load_local(subset, local_home)
    else:
        documents, labels = _load_downloaded(subset, data_home)
    return _stratified_sample(documents, labels, sample_size, random_state)


def load_train_test(
    train_sample_size: int | None = 6_000,
    test_sample_size: int | None = 2_000,
    data_home: str | Path | None = None,
    random_state: int = RANDOM_STATE,
) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    train_docs, train_labels = load_dataset("train", train_sample_size, data_home, random_state)
    test_docs, test_labels = load_dataset("test", test_sample_size, data_home, random_state)
    return train_docs, train_labels, test_docs, test_labels


def split_newsgroups(
    documents: list[str],
    labels: np.ndarray,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    train_docs, test_docs, train_labels, test_labels = train_test_split(
        documents,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_state,
    )
    return list(train_docs), list(test_docs), np.asarray(train_labels), np.asarray(test_labels)


def dataset_summary(documents: list[str], labels: np.ndarray) -> dict:
    classes, counts = np.unique(labels, return_counts=True)
    class_counts = [
        {"label": int(label), "name": CLASS_NAMES.get(int(label), str(label)), "rows": int(count)}
        for label, count in zip(classes, counts, strict=True)
    ]
    word_counts = [len(document.split()) for document in documents]
    return {
        "rows": len(documents),
        "classes": len(classes),
        "class_counts": class_counts,
        "avg_words": round(float(np.mean(word_counts)), 2) if word_counts else 0.0,
        "min_words": int(np.min(word_counts)) if word_counts else 0,
        "max_words": int(np.max(word_counts)) if word_counts else 0,
    }
