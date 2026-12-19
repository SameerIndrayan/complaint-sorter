import numpy as np
import pytest

from complaint_sorter.baseline import TfidfBaseline

# tiny hand written training set, three classes with clear vocab
TEXTS = [
    "the debt collector keeps calling me about a debt i do not owe",
    "collector called my work about an old collection account",
    "collection agency threatened to sue over a debt that is not mine",
    "my mortgage servicer lost my escrow payment and charged a late fee",
    "the mortgage company refused my loan modification and started foreclosure",
    "escrow shortage on my mortgage after the servicer transfer",
    "my credit card was charged twice and the bank refused the dispute",
    "credit card company raised my interest rate without notice",
    "unauthorized charge on my credit card statement was not reversed",
]
LABELS = ["debt_collection"] * 3 + ["mortgage"] * 3 + ["credit_card"] * 3


@pytest.fixture(scope="module")
def model():
    return TfidfBaseline(alpha=0.1).fit(TEXTS, LABELS)


def test_learns_training_set(model):
    assert list(model.predict(TEXTS)) == LABELS


def test_new_text_goes_to_right_class(model):
    assert model.predict(["a collector keeps calling about a debt"])[0] == "debt_collection"
    assert model.predict(["foreclosure notice from my mortgage servicer"])[0] == "mortgage"


def test_probabilities_sum_to_one(model):
    proba = model.predict_proba(TEXTS[:4])
    assert proba.shape == (4, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_top_k_sorted_and_sized(model):
    out = model.top_k(["escrow and late fee on my mortgage"], k=3)[0]
    assert len(out) == 3
    probs = [p for _, p in out]
    assert probs == sorted(probs, reverse=True)
    assert out[0][0] == "mortgage"
    assert {c for c, _ in out} == {"mortgage", "debt_collection", "credit_card"}


def test_top_terms_are_words_from_the_text(model):
    text = "escrow shortage and a foreclosure letter"
    terms = model.top_terms(text, "mortgage", n=5)
    assert terms, "expected at least one positive term"
    assert all(t in text for t, _ in terms)
    assert [w for _, w in terms] == sorted([w for _, w in terms], reverse=True)


def test_save_and_load_round_trip(model, tmp_path):
    path = tmp_path / "m.joblib"
    model.save(path)
    again = TfidfBaseline.load(path)
    assert np.allclose(again.predict_proba(TEXTS), model.predict_proba(TEXTS))


@pytest.mark.parametrize("classifier,features", [("svm_calibrated", "word+char"), ("svm_calibrated", "word"),
                                                 ("logreg", "word")])
def test_other_settings_give_probabilities_and_terms(classifier, features):
    # calibrated svm needs 3 rows per class for its 3 inner folds, the tiny set has exactly 3
    m = TfidfBaseline(alpha=0.5, classifier=classifier, features=features).fit(TEXTS, LABELS)
    assert m.settings == {"classifier": classifier, "features": features, "alpha": 0.5, "max_features": 100_000}
    proba = m.predict_proba(TEXTS)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert m.top_k(["foreclosure notice from my mortgage servicer"], k=1)[0][0][0] == "mortgage"
    text = "escrow shortage and a foreclosure letter"
    assert all(t in text for t, _ in m.top_terms(text, "mortgage", n=5))


def test_unknown_setting_is_rejected():
    with pytest.raises(ValueError):
        TfidfBaseline(classifier="naive_bayes")
    with pytest.raises(ValueError):
        TfidfBaseline(features="char")
