"""Run the full training and evaluation pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import train_pipeline


def main() -> None:
    metadata = train_pipeline(train_sample_size=6_000, test_sample_size=2_000, cv_folds=3)
    print(f"Best model: {metadata['best_model']}")
    print(f"Accuracy: {metadata['metrics']['accuracy']}")
    print("Serve with: uvicorn src.api:app --reload")


if __name__ == "__main__":
    main()
