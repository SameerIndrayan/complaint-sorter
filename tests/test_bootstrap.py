import json

import pandas as pd
import pytest

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.bootstrap import compare, format_table, main, paired_counts
from test_transformer import tiny  # tiny random bert, nothing downloaded


class Fixed:
    """predicts a fixed list, so the counts are known by hand"""

    def __init__(self, preds):
        self.preds = list(preds)

    def predict(self, texts):
        assert len(texts) == len(self.preds)
        return self.preds


def run_json(macro_f1):
    return {"redaction_mode": "mask", "test": {"macro_f1": macro_f1}}


TEST = pd.DataFrame({
    "narrative": ["late fee on my mortgage", "collector keeps calling", "card charged twice", "XXXX took my deposit"],
    "product_class": ["mortgage", "debt_collection", "credit_card", "checking_savings"],
})


def test_paired_counts_by_hand():
    truth = ["a", "a", "b", "b", "c"]
    a = ["a", "a", "b", "c", "a"]  # right on rows 0 1 2
    b = ["a", "b", "c", "b", "a"]  # right on rows 0 3
    assert paired_counts(truth, a, b) == {"both_right": 1, "only_a_right": 2, "only_b_right": 1, "both_wrong": 1,
                                          "same_prediction": 2}  # rows 0 and 4 agree


def test_compare_same_model_twice_gives_zero_gap():
    preds = ["mortgage", "credit_reporting", "credit_card", "checking_savings"]  # one miss
    out = compare(TEST, {"x": (Fixed(preds), run_json(0.0)), "y": (Fixed(preds), run_json(0.0))}, n_boot=200)
    d = out["bootstrap"]["diff"]
    assert (d["low"], d["high"], d["point"]) == (0.0, 0.0, 0.0)
    assert out["paired_counts"]["only_a_right"] == out["paired_counts"]["only_b_right"] == 0
    assert out["matches_run_json"] is False  # 0.0 in the json is not the real score


def test_compare_checks_run_json_and_order():
    right = TEST["product_class"].tolist()
    wrong = ["mortgage", "mortgage", "credit_card", "checking_savings"]
    # wrong: mortgage f1 2/3, debt_collection 0 (never predicted, seen once), credit_card 1, checking 1, macro 2.667/4
    out = compare(TEST, {"good": (Fixed(right), run_json(1.0)), "bad": (Fixed(wrong), run_json((2 / 3 + 2) / 4))},
                  n_boot=200)
    assert (out["a"], out["b"]) == ("good", "bad")
    assert out["bootstrap"]["diff"]["point"] == pytest.approx(1 - (2 / 3 + 2) / 4)
    assert out["bootstrap"]["diff"]["low"] >= 0.0  # good is never worse on any resample
    assert out["matches_run_json"] is True
    assert "good minus bad" in format_table(out)


def test_compare_needs_two_models():
    with pytest.raises(ValueError):
        compare(TEST, {"x": (Fixed(["mortgage"] * 4), run_json(0.0))})


def test_main_on_the_extract_with_tiny_models(tmp_path):
    texts = ["late fee on my mortgage escrow", "debt collector keeps calling", "card charged twice"] * 2
    labels = ["mortgage", "debt_collection", "credit_card"] * 2
    TfidfBaseline(alpha=0.1).fit(texts, labels).save(tmp_path / "tfidf.joblib")
    tiny().save(tmp_path / "bert")
    (tmp_path / "tfidf.json").write_text(json.dumps(run_json(0.5)))
    (tmp_path / "bert.json").write_text(json.dumps(run_json(0.5)))
    out = tmp_path / "boot.json"
    main(["--model", str(tmp_path / "tfidf.joblib"), "--results", str(tmp_path / "tfidf.json"),
          "--bert-model", str(tmp_path / "bert"), "--bert-results", str(tmp_path / "bert.json"),
          "--n-boot", "50", "--out", str(out)])
    result = json.loads(out.read_text())
    assert (result["a"], result["b"]) == ("tfidf", "bert")
    assert result["test_rows"] == 1190  # the committed extract's test window
    assert sum(v for k, v in result["paired_counts"].items() if k != "same_prediction") == 1190
    assert result["bootstrap"]["n_boot"] == 50
    assert result["matches_run_json"] is False  # toy models are not the ones in the json


def test_main_stops_on_missing_model(tmp_path):
    with pytest.raises(SystemExit):
        main(["--model", str(tmp_path / "nope.joblib"), "--out", str(tmp_path / "b.json")])
