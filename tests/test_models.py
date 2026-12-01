from src.models import build_models, cross_validate_models, select_best_model


def test_model_registry():
    assert set(build_models()) == {"logistic_regression", "complement_nb", "sgd_log_loss"}


def test_cross_validation_and_selection(sample_corpus):
    documents, labels = sample_corpus
    scores = cross_validate_models(build_models(), documents, labels, cv_folds=2)
    assert set(scores) == {"logistic_regression", "complement_nb", "sgd_log_loss"}
    for metrics in scores.values():
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["macro_f1"] <= 1
        assert 0 <= metrics["balanced_accuracy"] <= 1
    assert select_best_model(scores) in scores
