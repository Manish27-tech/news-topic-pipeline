import numpy as np
import pytest

TOPIC_TERMS = {
    6: ["forsale", "selling", "price", "shipping", "condition"],
    7: ["engine", "car", "toyota", "mileage", "dealer"],
    10: ["hockey", "puck", "goalie", "period", "playoffs"],
    11: ["encryption", "clipper", "key", "privacy", "cipher"],
    14: ["nasa", "orbit", "spacecraft", "launch", "telescope"],
}


@pytest.fixture()
def sample_corpus():
    rng = np.random.default_rng(42)
    documents = []
    labels = []
    shared = ["the", "and", "for", "with", "this", "from", "about", "would"]
    for label, terms in TOPIC_TERMS.items():
        for index in range(20):
            words = [
                terms[index % len(terms)],
                terms[(index + 1) % len(terms)],
                terms[(index + 2) % len(terms)],
                *rng.choice(shared, size=8, replace=True).tolist(),
            ]
            documents.append(" ".join(words))
            labels.append(label)
    return documents, np.asarray(labels, dtype=int)


@pytest.fixture()
def fitted_model(sample_corpus):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import ComplementNB
    from sklearn.pipeline import Pipeline

    documents, labels = sample_corpus
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")),
            ("clf", ComplementNB(alpha=0.3)),
        ]
    ).fit(documents, labels)
