from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.clean import clean_text
from complaint_sorter.issue_model import IssueRouter
from complaint_sorter.predict import route
from complaint_sorter.transformer import BertClassifier, fine_tune
from tiny_bert import tiny

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")

# synthetic three class training set, only here to get a tiny model on disk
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

# issues for the same nine texts, two per product so each product gets a real model
ISSUES = ["debt_not_owed", "communication_tactics", "debt_not_owed",
          "payment_process", "struggling_to_pay", "payment_process",
          "purchase_dispute", "fees_interest", "purchase_dispute"]
RAW_ISSUES = ["Attempts to collect debt not owed", "Communication tactics", "Attempts to collect debt not owed",
              "Trouble during payment process", "Struggling to pay mortgage", "Trouble during payment process",
              "Problem with a purchase shown on your statement", "Fees or interest",
              "Problem with a purchase shown on your statement"]


@pytest.fixture(scope="module")
def tiny_model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("m") / "tiny.joblib"
    TfidfBaseline(alpha=0.1).fit(TEXTS, LABELS).save(path)
    return path


@pytest.fixture(scope="module")
def tiny_issue_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("i") / "issues.joblib"
    IssueRouter(alpha=0.1).fit(TEXTS, LABELS, ISSUES, RAW_ISSUES).save(path)
    return path


@pytest.fixture(scope="module")
def tiny_bert_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("b") / "bert"
    model = tiny()  # same three classes as the tf-idf model
    fine_tune(model, TEXTS, LABELS, epochs=30, batch_size=3, lr=1e-2, warmup=0.0, seed=0, log=lambda s: None)  # learns the nine rows
    model.save(path)
    return path


def use_models(monkeypatch, product, issues, bert):
    monkeypatch.setenv("COMPLAINT_SORTER_MODEL", str(product))
    monkeypatch.setenv("COMPLAINT_SORTER_ISSUE_MODEL", str(issues))
    monkeypatch.setenv("COMPLAINT_SORTER_BERT_MODEL", str(bert))


def test_route_returns_product_confidence_and_sorted_top3(tiny_model_path):
    res = route(TfidfBaseline.load(tiny_model_path), "A debt collector called about XXXX debt I do not owe {$400.00}")
    assert res["product"] == "debt_collection"
    assert res["product_name"] == "Debt collection"
    assert 0 < res["confidence"] <= 1
    confs = [r["confidence"] for r in res["top"]]
    assert confs == sorted(confs, reverse=True) and len(confs) == 3
    assert np.isclose(sum(confs), 1.0)  # three classes so top-3 is all of them
    assert "_amount_" in res["cleaned"] and "XXXX" not in res["cleaned"]
    assert "debt" in res["terms"] or "collector" in res["terms"]


def test_route_without_issue_model_has_no_issue(tiny_model_path):
    res = route(TfidfBaseline.load(tiny_model_path), "escrow shortage on my mortgage")
    assert "issue" not in res


def test_route_returns_issue_inside_the_predicted_product(tiny_model_path, tiny_issue_path):
    res = route(TfidfBaseline.load(tiny_model_path), "my mortgage escrow payment was lost and a late fee charged",
                issue_model=IssueRouter.load(tiny_issue_path))
    assert res["product"] == "mortgage"
    assert res["issue"] == "payment_process" and type(res["issue"]) is str and type(res["product"]) is str
    assert res["issue_name"] == "Trouble during payment process"
    assert {r["issue"] for r in res["issue_top"]} == {"payment_process", "struggling_to_pay"}  # only mortgage issues
    assert 0.5 < res["issue_confidence"] <= 1  # two issues so the winner is above a half
    assert np.isclose(sum(r["confidence"] for r in res["issue_top"]), 1.0)
    assert np.isclose(res["route_confidence"], res["confidence"] * res["issue_confidence"])


def test_route_with_bert_gives_product_issue_and_no_terms(tiny_bert_path, tiny_issue_path):
    bert = BertClassifier.load(tiny_bert_path)
    text = "my mortgage escrow payment was lost and a late fee charged"
    res = route(bert, text, issue_model=IssueRouter.load(tiny_issue_path))
    assert res["product"] == "mortgage" and res["product_name"] == "Mortgage"
    direct = bert.top_k([clean_text(text, "mask")], k=3)[0]  # same cleaning route does
    assert [(r["product"], r["confidence"]) for r in res["top"]] == [(c, p) for c, p in direct]  # the answer is bert's own top-3
    assert np.isclose(sum(r["confidence"] for r in res["top"]), 1.0)  # three classes so top-3 is all of them
    assert res["terms"] == []  # no per term weights in bert
    assert res["issue"] == "payment_process"  # tf-idf issue model inside the product bert picked
    assert {r["issue"] for r in res["issue_top"]} == {"payment_process", "struggling_to_pay"}
    assert np.isclose(res["route_confidence"], res["confidence"] * res["issue_confidence"])


def test_route_rejects_empty(tiny_model_path):
    with pytest.raises(ValueError):
        route(TfidfBaseline.load(tiny_model_path), "   XXXX  ")


@pytest.mark.parametrize("text", ["XXXX/XXXX", "XX/XX/XXXX.", "{$250.00} - XX/XX/XXXX", "!!!", "?"])
def test_route_rejects_placeholders_and_punctuation_only(tiny_model_path, text):
    with pytest.raises(ValueError):  # these leave only / . - or ! after the drop clean, no word for the model to read
        route(TfidfBaseline.load(tiny_model_path), text)


@pytest.mark.parametrize("text", ["XXXX/XXXX escrow", "late fee", "XX/XX/XXXX 30 days late"])
def test_route_keeps_short_text_with_a_word(tiny_model_path, text):
    assert route(TfidfBaseline.load(tiny_model_path), text)["product"] in LABELS  # one real word is enough


def test_streamlit_chat_answers(tiny_model_path, tiny_issue_path, tiny_bert_path, monkeypatch):
    use_models(monkeypatch, tiny_model_path, tiny_issue_path, tiny_bert_path)
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.radio[0].value == "TF-IDF (linear SVM)"  # baseline is the default
    at.chat_input[0].set_value("my mortgage servicer added an escrow shortage").run()
    assert not at.exception
    assert any("Mortgage" in m.value for m in at.markdown)
    assert any(m.value.startswith("Issue: **Trouble during payment process**") for m in at.markdown)
    assert any(c.value == "Product from TF-IDF (linear SVM)" for c in at.caption)
    assert any(c.value.startswith("TF-IDF terms that pushed it there: ") for c in at.caption)


def test_streamlit_chat_answers_with_bert(tiny_model_path, tiny_issue_path, tiny_bert_path, monkeypatch):
    use_models(monkeypatch, tiny_model_path, tiny_issue_path, tiny_bert_path)
    text = "my mortgage servicer added an escrow shortage"
    expected = route(BertClassifier.load(tiny_bert_path), text, issue_model=IssueRouter.load(tiny_issue_path))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value("Small BERT (4 layers)").run()
    assert not at.exception
    at.chat_input[0].set_value(text).run()
    assert not at.exception
    assert any(m.value == f"**Mortgage** at {expected['confidence']:.2f}" for m in at.markdown)  # bert's confidence, not tf-idf's
    assert any(m.value == f"Issue: **Trouble during payment process** at {expected['issue_confidence']:.2f} within Mortgage"
               for m in at.markdown)
    assert any(c.value == "Product from Small BERT (4 layers)" for c in at.caption)
    assert not any(c.value.startswith("TF-IDF terms") for c in at.caption)  # terms only for the baseline
    products = at.table[0].value  # top-3 products with their confidence
    assert list(products["product"]) == [r["product_name"] for r in expected["top"]] and len(products) == 3
    issues = at.table[1].value
    assert set(issues["issue"]) == {"Trouble during payment process", "Struggling to pay mortgage"}


def test_streamlit_history_keeps_each_answers_model(tiny_model_path, tiny_issue_path, tiny_bert_path, monkeypatch):
    use_models(monkeypatch, tiny_model_path, tiny_issue_path, tiny_bert_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.chat_input[0].set_value("my credit card was charged twice").run()
    at.radio[0].set_value("Small BERT (4 layers)").run()
    at.chat_input[0].set_value("a debt collector keeps calling").run()
    assert not at.exception
    made_by = [c.value for c in at.caption if c.value.startswith("Product from")]
    assert made_by == ["Product from TF-IDF (linear SVM)", "Product from Small BERT (4 layers)"]
    assert not any("None" in m.value for m in at.markdown)  # the history loop used to print a stray None on every rerun


def test_streamlit_without_bert_shows_how_to_make_it(tiny_model_path, tiny_issue_path, tmp_path, monkeypatch):
    use_models(monkeypatch, tiny_model_path, tiny_issue_path, tmp_path / "no_bert")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.error  # tf-idf still works
    at.radio[0].set_value("Small BERT (4 layers)").run()
    assert at.error and "complaint_sorter.transformer" in at.error[0].value


def test_streamlit_works_without_issue_model(tiny_model_path, tmp_path, monkeypatch):
    monkeypatch.setenv("COMPLAINT_SORTER_MODEL", str(tiny_model_path))
    monkeypatch.setenv("COMPLAINT_SORTER_ISSUE_MODEL", str(tmp_path / "missing.joblib"))
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.chat_input[0].set_value("my mortgage servicer added an escrow shortage").run()
    assert not at.exception
    assert not any(m.value.startswith("Issue:") for m in at.markdown)


def test_streamlit_without_model_shows_error(tmp_path, monkeypatch):
    monkeypatch.setenv("COMPLAINT_SORTER_MODEL", str(tmp_path / "missing.joblib"))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert at.error and "No model" in at.error[0].value
