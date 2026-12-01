from src.explain import save_term_importance, term_importance_rows


def test_term_importance_rows(fitted_model):
    rows = term_importance_rows(fitted_model, top_n=4)
    assert len(rows) == 20
    assert {row["class_name"] for row in rows} == {
        "misc.forsale",
        "rec.autos",
        "rec.sport.hockey",
        "sci.crypt",
        "sci.space",
    }
    assert all(row["rank"] <= 4 for row in rows)


def test_save_term_importance(fitted_model, tmp_path):
    output = save_term_importance(fitted_model, tmp_path / "terms.csv", top_n=2)
    assert output.exists()
    assert output.read_text(encoding="utf-8").startswith("label,class_name,rank,term,weight")
