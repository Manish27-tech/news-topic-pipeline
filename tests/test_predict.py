import pytest

from src.config import CLASS_NAMES
from src.predict import TopicPredictor


@pytest.fixture()
def predictor(fitted_model):
    return TopicPredictor(
        {
            "model": fitted_model,
            "best_model": "test",
            "class_names": CLASS_NAMES,
            "metrics": {"accuracy": 0.8, "macro_f1": 0.7},
            "train_rows": 80,
            "test_rows": 20,
        }
    )


def test_predict_returns_topics(predictor):
    result = predictor.predict(["nasa launched a new space telescope into orbit"], top_k=3)[0]
    assert result["label"] == 14
    assert result["label_name"] == "sci.space"
    assert result["topic_group"] == "Science"
    assert len(result["top_k"]) == 3
    assert 0 <= result["confidence"] <= 1


def test_empty_text_is_rejected(predictor):
    with pytest.raises(ValueError, match="non-empty"):
        predictor.predict(["   "])


def test_info(predictor):
    info = predictor.info()
    assert info["classes"] == 20
    assert info["metrics"]["macro_f1"] == 0.7
