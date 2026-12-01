import numpy as np

from src.data import clean_document, dataset_summary, split_newsgroups


def test_clean_document_removes_headers_quotes_and_footer():
    raw = "Newsgroups: sci.space\nSubject: launch\n\nMars launch is tomorrow.\n> old quote\nUseful details here.\n--\nSignature"
    cleaned = clean_document(raw)
    assert "Newsgroups" not in cleaned
    assert "old quote" not in cleaned
    assert "Signature" not in cleaned
    assert "Mars launch" in cleaned


def test_split_is_stratified(sample_corpus):
    documents, labels = sample_corpus
    train_x, test_x, train_y, test_y = split_newsgroups(documents, labels, test_size=0.25, random_state=7)
    assert len(train_x) + len(test_x) == len(documents)
    assert set(np.unique(train_y)) == set(np.unique(labels))
    assert set(np.unique(test_y)) == set(np.unique(labels))


def test_dataset_summary(sample_corpus):
    documents, labels = sample_corpus
    summary = dataset_summary(documents, labels)
    assert summary["rows"] == 100
    assert summary["classes"] == 5
    assert summary["avg_words"] > 0
    assert len(summary["class_counts"]) == 5
