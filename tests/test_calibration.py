import json
import math

import numpy as np
import pandas as pd
import pytest

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.labels import CLASSES as ALL
from complaint_sorter.calibration import (brier, evaluate_model, format_table, log_loss, main, score_probabilities,
                                          sigmoid_breakdown)
from test_transformer import tiny  # tiny random bert, nothing downloaded

# 4 rows, 2 classes, worked out on paper
CLASSES = ["a", "b"]
PROBA = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8]])
TRUTH = ["a", "b", "b", "a"]
# predicted a a b b, confidence 0.9 0.6 0.7 0.8, right on rows 0 and 2
# 10 bins: every row alone in its bin, gaps |1 - 0.9| |0 - 0.6| |1 - 0.7| |0 - 0.8|, ece = (0.1 + 0.6 + 0.3 + 0.8) / 4 = 0.45
# 5 bins: (0.8, 1] holds 0.9 right gap 0.1, (0.6, 0.8] holds 0.7 right and 0.8 wrong gap |1.5 - 1| = 0.5,
#         (0.4, 0.6] holds 0.6 wrong gap 0.6, ece = 1.2 / 4 = 0.3
# brier per row 0.02 0.72 0.18 1.28, mean 0.55


def test_score_probabilities_by_hand():
    r = score_probabilities(PROBA, CLASSES, TRUTH, bin_counts=(5, 10))
    assert r["accuracy"] == 0.5
    assert r["mean_confidence"] == pytest.approx(0.75)
    assert r["overconfidence"] == pytest.approx(0.25)
    assert r["ece"]["10"] == pytest.approx(1.8 / 4)
    assert r["ece"]["5"] == pytest.approx(0.3)
    assert r["mce_10"] == pytest.approx(0.8)  # the 0.8 that was wrong
    assert r["brier"] == pytest.approx(0.55)
    assert r["log_loss"] == pytest.approx(-(math.log(0.9) + math.log(0.4) + math.log(0.7) + math.log(0.2)) / 4)
    assert [b["count"] for b in r["bins_10"]] == [0, 0, 0, 0, 0, 1, 1, 1, 1, 0]  # 0.6 0.7 0.8 0.9 each sit on an upper edge


def test_brier_and_log_loss_perfect_and_worst():
    sure = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert brier(sure, np.array([0, 1])) == 0.0
    assert brier(sure, np.array([1, 0])) == 2.0  # all mass on the wrong class
    assert log_loss(sure, np.array([0, 1])) == pytest.approx(0.0)
    assert np.isfinite(log_loss(sure, np.array([1, 0])))  # clipped, not infinite


def test_score_probabilities_rejects_rows_not_summing_to_one():
    with pytest.raises(ValueError):
        score_probabilities(np.array([[0.5, 0.4]]), CLASSES, ["a"])


class Fake:
    """hand set probabilities, optionally with a broken top_k"""

    def __init__(self, proba, broken=None):
        self.proba = np.asarray(proba)
        self.broken = broken
        self.classes = CLASSES

    def predict_proba(self, texts):
        return self.proba

    def top_k(self, texts, k=3):
        if self.broken == "unsorted":
            return [[(CLASSES[0], row[0]), (CLASSES[1], row[1])] for row in self.proba]  # class order, not score order
        order = np.argsort(-self.proba, axis=1)[:, :k]
        return [[(CLASSES[j], float(row[j])) for j in idx] for row, idx in zip(self.proba, order)]


TEST = pd.DataFrame({"narrative": ["w", "x", "y", "z"], "product_class": TRUTH})
RUN = {"model": "fake", "redaction_mode": "mask", "test": {"accuracy": 0.5}}


def test_evaluate_model_checks_and_scores():
    r = evaluate_model(Fake(PROBA), RUN, TEST)
    assert r["checks"] == {"rows_sum_to_1": True, "top3_sorted": True, "top1_is_argmax": True}
    assert r["matches_run_json"] is True
    assert r["ece"]["10"] == pytest.approx(0.45)
    assert "sigmoid_breakdown" not in r  # not a calibrated svm


def test_evaluate_model_stops_on_unsorted_top_k():
    with pytest.raises(ValueError):
        evaluate_model(Fake(PROBA, broken="unsorted"), RUN, TEST)  # rows 2 and 3 come out low first


def test_evaluate_model_stops_on_bad_probabilities():
    with pytest.raises(ValueError):
        evaluate_model(Fake(PROBA * 0.9), RUN, TEST)


TEXTS = ["late fee on my mortgage escrow", "mortgage servicer lost my payment", "foreclosure on my home loan",
         "debt collector keeps calling", "collection agency calls my work", "collector says i owe old debt",
         "card charged twice", "credit card interest went up", "unauthorized charge on my card"]
LABELS = ["mortgage"] * 3 + ["debt_collection"] * 3 + ["credit_card"] * 3


def test_real_models_give_proper_rows_and_sorted_top3():
    svm = TfidfBaseline(alpha=0.1, classifier="svm_calibrated").fit(TEXTS, LABELS)
    for model in (svm, tiny()):
        proba = np.asarray(model.predict_proba(TEXTS))
        assert np.allclose(proba.sum(axis=1), 1.0)
        for row in model.top_k(TEXTS, k=3):
            scores = [p for _, p in row]
            assert scores == sorted(scores, reverse=True)


def test_sigmoid_breakdown_ends_at_predict_proba():
    svm = TfidfBaseline(alpha=0.1, classifier="svm_calibrated").fit(TEXTS, LABELS)
    b = sigmoid_breakdown(svm, TEXTS)
    assert b["folds"] == 3
    assert b["final_top_mean"] == pytest.approx(svm.predict_proba(TEXTS).max(axis=1).mean())  # same steps as sklearn
    assert sigmoid_breakdown(TfidfBaseline(alpha=0.1).fit(TEXTS, LABELS), TEXTS) is None  # logistic regression
    assert sigmoid_breakdown(tiny(), TEXTS) is None


def test_main_on_the_extract_with_tiny_models(tmp_path):
    texts = [f"{c.replace('_', ' ')} complaint number {i}" for c in ALL for i in range(3)]  # 3 per class so 3 fold calibration runs
    TfidfBaseline(alpha=0.1, classifier="svm_calibrated").fit(texts, [c for c in ALL for _ in range(3)]).save(
        tmp_path / "tfidf.joblib")
    tiny(classes=ALL).save(tmp_path / "bert")  # the test window has all 10 classes
    run = {"model": "toy", "redaction_mode": "mask", "val": {"accuracy": 0.0}, "test": {"accuracy": 0.0}}
    (tmp_path / "tfidf.json").write_text(json.dumps(run))
    (tmp_path / "bert.json").write_text(json.dumps(run))
    out, figs = tmp_path / "cal.json", tmp_path / "figs"
    main(["--model", str(tmp_path / "tfidf.joblib"), "--results", str(tmp_path / "tfidf.json"),
          "--bert-model", str(tmp_path / "bert"), "--bert-results", str(tmp_path / "bert.json"),
          "--out", str(out), "--fig-dir", str(figs)])
    result = json.loads(out.read_text())
    assert set(result["models"]) == {"tfidf", "bert"}
    for r in result["models"].values():
        assert r["n"] == 1190  # the committed extract's test window
        assert r["validation"]["n"] == 600
        assert sum(b["count"] for b in r["bins_10"]) == 1190
        assert 0.0 <= r["ece"]["10"] <= 1.0
        assert r["matches_run_json"] is False  # toy models are not the ones in the json
    for name in ("reliability_tfidf.png", "reliability_both.png", "reliability_bert.png"):
        assert (figs / name).read_bytes()[:4] == b"\x89PNG"
    assert "ECE, 10 bins" in format_table(result["models"])


def test_main_stops_on_missing_model(tmp_path):
    with pytest.raises(SystemExit):
        main(["--model", str(tmp_path / "nope.joblib"), "--models", "tfidf", "--out", str(tmp_path / "c.json")])
