from src.evaluate import evaluate_model


def test_holdout_metrics(sample_corpus, fitted_model):
    documents, labels = sample_corpus
    metrics = evaluate_model(fitted_model, documents, labels)
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1
    assert 0 <= metrics["balanced_accuracy"] <= 1
    assert len(metrics["labels"]) == 5
    assert len(metrics["confusion_matrix"]) == 5
    assert "top_3_accuracy" in metrics
    assert len(metrics["per_class"]) == 5
