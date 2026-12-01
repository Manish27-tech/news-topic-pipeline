from src.features import build_vectorizer, class_term_importance, topic_group


def test_vectorizer_learns_word_and_bigram_features(sample_corpus):
    documents, _ = sample_corpus
    vectorizer = build_vectorizer()
    matrix = vectorizer.fit_transform(documents)
    assert matrix.shape[0] == len(documents)
    assert matrix.shape[1] > 0
    assert any(" " in term for term in vectorizer.get_feature_names_out()[:100])


def test_topic_group_mapping():
    assert topic_group(14) == "Science"
    assert topic_group("rec.sport.hockey") == "Sports"
    assert topic_group(999) == "Other"


def test_class_term_importance(fitted_model):
    importance = class_term_importance(fitted_model, top_n=3)
    assert len(importance) == 5
    assert all(len(terms) == 3 for terms in importance.values())
