from fastapi.testclient import TestClient

from src.api import create_app


class FakePredictor:
    def info(self):
        return {"best_model": "fake", "classes": 20, "metrics": {"accuracy": 0.8}}

    def predict(self, texts, top_k=3):
        return [
            {
                "label": 11,
                "label_name": "sci.space",
                "topic_group": "Science",
                "confidence": 0.91,
                "top_k": [
                    {
                        "label": 11,
                        "label_name": "sci.space",
                        "topic_group": "Science",
                        "probability": 0.91,
                    }
                ],
            }
            for _ in texts
        ]


def test_health_classes_and_examples():
    client = TestClient(create_app(FakePredictor()))
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    assert len(client.get("/api/classes").json()["classes"]) == 20
    assert len(client.get("/api/examples").json()["examples"]) == 3


def test_prediction_endpoints():
    client = TestClient(create_app(FakePredictor()))
    response = client.post("/api/predict", json={"text": "A telescope in orbit", "top_k": 3})
    assert response.status_code == 200
    assert response.json()["topic_group"] == "Science"
    batch = client.post("/api/predict/batch", json={"texts": ["space", "hockey"]})
    assert batch.status_code == 200
    assert len(batch.json()) == 2


def test_validation_errors():
    client = TestClient(create_app(FakePredictor()))
    assert client.post("/api/predict", json={"text": "", "top_k": 3}).status_code == 422
    assert client.post("/api/predict/batch", json={"texts": []}).status_code == 422
