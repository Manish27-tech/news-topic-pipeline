"""Export a reproducible 20 Newsgroups sample as JSON Lines."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR
from src.data import load_dataset


def main() -> None:
    documents, labels = load_dataset("train", sample_size=6_000)
    output = DATA_DIR / "news_sample.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for text, label in zip(documents, labels, strict=True):
            handle.write(json.dumps({"text": text, "label": int(label)}) + "\n")
    print(f"Saved {len(documents):,} documents to {output}")


if __name__ == "__main__":
    main()
