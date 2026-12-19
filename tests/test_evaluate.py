import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_recall_fscore_support

from complaint_sorter.evaluate import confusion, per_class, summarize, top_k_accuracy

LABELS = ["a", "b", "c"]
# 12 rows worked out on paper
Y_TRUE = list("aaaaabbbbccc")
Y_PRED = list("aaabcbbbaccc")
# true a: 3 right, one called b, one called c
# true b: 3 right, one called a
# true c: 3 right
CM = [[3, 1, 1],
      [1, 3, 0],
      [0, 0, 3]]


def test_confusion_matches_paper():
    assert confusion(Y_TRUE, Y_PRED, LABELS).tolist() == CM


def test_per_class_matches_hand_values():
    rows = {r["class"]: r for r in per_class(np.array(CM), LABELS)}
    # a: precision 3/4, recall 3/5, f1 = 2*.75*.6/1.35 = 2/3
    assert rows["a"]["precision"] == pytest.approx(0.75)
    assert rows["a"]["recall"] == pytest.approx(0.6)
    assert rows["a"]["f1"] == pytest.approx(2 / 3)
    # b: precision 3/4, recall 3/4, f1 3/4
    assert rows["b"]["precision"] == pytest.approx(0.75)
    assert rows["b"]["recall"] == pytest.approx(0.75)
    assert rows["b"]["f1"] == pytest.approx(0.75)
    # c: precision 3/4, recall 1, f1 = 1.5/1.75 = 6/7
    assert rows["c"]["precision"] == pytest.approx(0.75)
    assert rows["c"]["recall"] == pytest.approx(1.0)
    assert rows["c"]["f1"] == pytest.approx(6 / 7)
    assert [rows[k]["support"] for k in LABELS] == [5, 4, 3]


def test_summary_hand_values():
    s = summarize(Y_TRUE, Y_PRED, LABELS)
    assert s["n"] == 12
    assert s["accuracy"] == pytest.approx(9 / 12)
    assert s["macro_f1"] == pytest.approx((2 / 3 + 0.75 + 6 / 7) / 3)  # 0.757937
    assert s["weighted_f1"] == pytest.approx((5 * 2 / 3 + 4 * 0.75 + 3 * 6 / 7) / 12)  # 0.742063


def test_agrees_with_sklearn():
    p, r, f, sup = precision_recall_fscore_support(Y_TRUE, Y_PRED, labels=LABELS, average=None, zero_division=0)
    rows = per_class(confusion(Y_TRUE, Y_PRED, LABELS), LABELS)
    assert np.allclose([x["precision"] for x in rows], p)
    assert np.allclose([x["recall"] for x in rows], r)
    assert np.allclose([x["f1"] for x in rows], f)
    assert summarize(Y_TRUE, Y_PRED, LABELS)["macro_f1"] == pytest.approx(f1_score(Y_TRUE, Y_PRED, average="macro"))


def test_class_never_seen_or_predicted_scores_zero():
    rows = per_class(confusion(["a", "b"], ["a", "b"], ["a", "b", "z"]), ["a", "b", "z"])
    assert rows[2] == {"class": "z", "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}


def test_unknown_label_raises():
    with pytest.raises(KeyError):
        confusion(["a"], ["q"], LABELS)


def test_top_k_accuracy_hand_counted():
    ranked = [["a", "b", "c"], ["c", "b", "a"], ["b", "c", "a"], ["c", "a", "b"]]
    truth = ["a", "a", "a", "b"]
    assert top_k_accuracy(truth, ranked, 1) == pytest.approx(1 / 4)  # only row 0
    assert top_k_accuracy(truth, ranked, 2) == pytest.approx(1 / 4)  # row 3 has b third
    assert top_k_accuracy(truth, ranked, 3) == pytest.approx(1.0)
