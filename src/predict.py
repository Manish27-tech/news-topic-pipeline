"""Inference wrapper for the trained topic classifier."""

from __future__ import annotations

from pathlib import Path

import joblib

from .config import CLASS_NAMES, MODEL_PATH, TOPIC_GROUPS


class ModelNotFoundError(FileNotFoundError):
    pass


class TopicPredictor:
    def __init__(self, artifact: dict):
        self.artifact = artifact
        self.model = artifact["model"]
        self.class_names = {
            int(key): value for key, value in artifact.get("class_names", CLASS_NAMES).items()
        }

    @classmethod
    def load(cls, path: str | Path | None = None) -> TopicPredictor:
        model_path = Path(path or MODEL_PATH)
        if not model_path.exists():
            raise ModelNotFoundError(
                f"Model artifact not found at {model_path}. Train it with: python -m src.train"
            )
        return cls(joblib.load(model_path))

    def info(self) -> dict:
        metrics = self.artifact.get("metrics", {})
        return {
            "best_model": self.artifact.get("best_model"),
            "trained_at": self.artifact.get("trained_at"),
            "train_rows": self.artifact.get("train_rows"),
            "test_rows": self.artifact.get("test_rows"),
            "classes": len(self.class_names),
            "class_names": self.class_names,
            "metrics": {
                key: metrics.get(key)
                for key in ("accuracy", "macro_f1", "balanced_accuracy", "top_3_accuracy")
                if key in metrics
            },
        }

    def predict(self, texts: list[str], top_k: int = 3) -> list[dict]:
        if not texts:
            raise ValueError("at least one text is required")
        cleaned = []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("each text must be a non-empty string")
            cleaned.append(text.strip())
        probabilities = self.model.predict_proba(cleaned)
        classes = [int(value) for value in self.model.classes_]
        limit = max(1, min(top_k, len(classes)))
        results = []
        for row in probabilities:
            order = row.argsort()[::-1][:limit]
            top = [
                {
                    "label": classes[index],
                    "label_name": self.class_names.get(classes[index], str(classes[index])),
                    "topic_group": TOPIC_GROUPS.get(
                        self.class_names.get(classes[index], ""), "Other"
                    ),
                    "probability": round(float(row[index]), 4),
                }
                for index in order
            ]
            results.append(
                {
                    "label": top[0]["label"],
                    "label_name": top[0]["label_name"],
                    "topic_group": top[0]["topic_group"],
                    "confidence": top[0]["probability"],
                    "top_k": top,
                }
            )
        return results


def load_predictor(path: str | Path | None = None) -> TopicPredictor:
    return TopicPredictor.load(path)
