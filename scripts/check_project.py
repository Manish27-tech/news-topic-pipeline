"""Validate the source tree and core imports."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.api import create_app
from src.config import CLASS_NAMES
from src.features import build_vectorizer

REQUIRED = ["src/train.py", "src/api.py", "web/index.html", "README.md"]


def main() -> None:
    missing = [path for path in REQUIRED if not (ROOT / path).exists()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    assert len(CLASS_NAMES) == 20
    assert build_vectorizer().max_features == 30_000
    assert create_app().title == "News Topic API"
    print("News topic project checks passed")


if __name__ == "__main__":
    main()
