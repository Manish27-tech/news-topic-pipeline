from src.train import train_pipeline


def test_train_pipeline_writes_artifacts(sample_corpus, tmp_path):
    documents, labels = sample_corpus
    metadata = train_pipeline(
        documents=documents,
        labels=labels,
        cv_folds=2,
        random_state=42,
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
        run_importance=False,
    )
    assert metadata["best_model"] in {"logistic_regression", "complement_nb", "sgd_log_loss"}
    assert (tmp_path / "artifacts" / "model.joblib").exists()
    assert (tmp_path / "reports" / "metrics.json").exists()
    assert (tmp_path / "reports" / "cv_results.json").exists()
    assert metadata["train_rows"] + metadata["test_rows"] == 100
    assert 0 <= metadata["metrics"]["accuracy"] <= 1
