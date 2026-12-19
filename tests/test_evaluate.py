import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_recall_fscore_support

from complaint_sorter.evaluate import (bin_index, calibration_bins, check_probabilities, check_top_k, confusion,
                                       expected_calibration_error, max_calibration_error, per_class, summarize,
                                       top_k_accuracy)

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


# paired bootstrap

from complaint_sorter.evaluate import bootstrap_indices, macro_f1_counts, paired_bootstrap, percentile_interval  # noqa: E402


def test_identical_predictions_give_zero_width_difference():
    out = paired_bootstrap(Y_TRUE, Y_PRED, list(Y_PRED), LABELS, n_boot=2000, seed=3)
    assert out["diff"]["low"] == 0.0 and out["diff"]["high"] == 0.0  # same rows same predictions so every resample ties
    assert out["diff"]["point"] == 0.0
    assert out["diff"]["share_tied"] == 1.0
    assert out["a"] == out["b"]
    assert out["a"]["low"] < out["a"]["point"] < out["a"]["high"]  # each model alone still has a real width


def test_perfect_model_interval_is_one_to_one():
    out = paired_bootstrap(Y_TRUE, Y_TRUE, Y_PRED, LABELS, n_boot=500)
    assert (out["a"]["low"], out["a"]["high"]) == (1.0, 1.0)
    assert out["diff"]["low"] >= 0.0  # a perfect model can never lose a resample


def test_hand_resamples():
    truth = ["a", "a", "b", "b"]
    perfect = ["a", "a", "b", "b"]
    one_off = ["a", "b", "b", "b"]  # second a called b
    idx = np.array([[0, 1, 2, 3],  # whole set: b model a f1 2/3, b f1 4/5, macro 11/15
                    [0, 0, 2, 2],  # only rows both get right, macro 1
                    [1, 1, 3, 3]])  # a f1 0, b f1 2*2/(4+2) = 2/3, macro 1/3
    out = paired_bootstrap(truth, perfect, one_off, ["a", "b"], indices=idx, level=0.5)
    assert out["n_boot"] == 3
    assert out["b"]["point"] == pytest.approx(11 / 15)
    assert out["b"]["boot_mean"] == pytest.approx((11 / 15 + 1 + 1 / 3) / 3)
    assert out["a"]["boot_mean"] == 1.0
    # diffs are 4/15, 0, 2/3, sorted 0, 4/15, 2/3, 25th and 75th percentile sit halfway between neighbours
    assert out["diff"]["low"] == pytest.approx(2 / 15)
    assert out["diff"]["high"] == pytest.approx(7 / 15)
    assert out["diff"]["point"] == pytest.approx(4 / 15)
    assert out["diff"]["share_a_better"] == pytest.approx(2 / 3)
    assert out["diff"]["share_tied"] == pytest.approx(1 / 3)
    assert out["diff"]["share_b_better"] == 0.0


def test_resample_scores_match_sklearn():
    idx = bootstrap_indices(len(Y_TRUE), 40, seed=1)
    other = list("abcabcabcabc")
    out = paired_bootstrap(Y_TRUE, Y_PRED, other, LABELS, indices=idx)
    # sklearn only averages over labels present in the resample, same rule as macro_f1_counts
    expect_a = [f1_score([Y_TRUE[i] for i in row], [Y_PRED[i] for i in row], average="macro") for row in idx]
    expect_b = [f1_score([Y_TRUE[i] for i in row], [other[i] for i in row], average="macro") for row in idx]
    assert out["a"]["boot_mean"] == pytest.approx(np.mean(expect_a))
    assert out["b"]["boot_mean"] == pytest.approx(np.mean(expect_b))
    assert out["a"]["point"] == pytest.approx(summarize(Y_TRUE, Y_PRED, LABELS)["macro_f1"])  # 0.757937 from the paper matrix


def test_chunk_size_and_seed():
    one = paired_bootstrap(Y_TRUE, Y_PRED, list("abcabcabcabc"), LABELS, n_boot=300, seed=7, chunk=1)
    big = paired_bootstrap(Y_TRUE, Y_PRED, list("abcabcabcabc"), LABELS, n_boot=300, seed=7, chunk=1000)
    assert one == big  # chunking only saves memory
    other_seed = paired_bootstrap(Y_TRUE, Y_PRED, list("abcabcabcabc"), LABELS, n_boot=300, seed=8)
    assert other_seed["diff"]["boot_mean"] != one["diff"]["boot_mean"]


def test_macro_f1_counts_skips_absent_class():
    # class 0: tp 2 fp 0 fn 1 -> 4/5, class 1 never seen or predicted -> left out
    assert macro_f1_counts(np.array([2, 0]), np.array([0, 0]), np.array([1, 0])) == pytest.approx(0.8)
    # class 1 seen once and missed -> f1 0 and it counts, (4/5 + 0) / 2
    assert macro_f1_counts(np.array([2, 0]), np.array([0, 0]), np.array([1, 1])) == pytest.approx(0.4)


def test_percentile_interval_hand_values():
    assert percentile_interval(np.arange(101.0), 0.90) == pytest.approx((5.0, 95.0))
    assert percentile_interval(np.arange(101.0), 0.95) == pytest.approx((2.5, 97.5))


def test_bootstrap_bad_input():
    with pytest.raises(ValueError):
        paired_bootstrap(["a"], ["a", "b"], ["a"], LABELS)
    with pytest.raises(ValueError):
        paired_bootstrap([], [], [], LABELS)
    with pytest.raises(KeyError):
        paired_bootstrap(["a"], ["q"], ["a"], LABELS)


# calibration, 8 rows worked out on paper with 10 bins
CONF = [0.95, 0.92, 0.85, 0.70, 0.65, 0.62, 0.40, 0.35]
HIT = [1, 1, 0, 1, 0, 0, 1, 0]
# bin (0.9, 1]   0.95 0.92       conf sum 1.87  hits 2  gap |1.87 - 2| = 0.13
# bin (0.8, 0.9] 0.85            conf sum 0.85  hits 0  gap 0.85
# bin (0.6, 0.7] 0.70 0.65 0.62  conf sum 1.97  hits 1  gap 0.97  (0.70 sits on the edge so it goes down)
# bin (0.3, 0.4] 0.40 0.35       conf sum 0.75  hits 1  gap 0.25  (same for 0.40)
# ece = sum of gaps / 8 = 2.2 / 8 = 0.275


def test_ece_matches_hand_value():
    assert expected_calibration_error(CONF, HIT, n_bins=10) == pytest.approx(0.275)


def test_calibration_bins_by_hand():
    bins = calibration_bins(CONF, HIT, n_bins=10)
    assert [b["count"] for b in bins] == [0, 0, 0, 2, 0, 0, 3, 0, 1, 2]
    assert bins[6]["mean_confidence"] == pytest.approx(1.97 / 3)
    assert bins[6]["accuracy"] == pytest.approx(1 / 3)
    assert bins[9]["accuracy"] == 1.0
    assert bins[0]["accuracy"] is None and bins[0]["mean_confidence"] is None  # empty bin stays empty
    assert (bins[3]["low"], bins[3]["high"]) == (0.3, 0.4)


def test_mce_is_worst_bin():
    assert max_calibration_error(CONF, HIT, n_bins=10) == pytest.approx(0.85)  # the lone 0.85 that was wrong


def test_ece_two_bins_by_hand():
    # (0, 0.5]: 0.3 0.45 0.5 hits 0 1 1, conf sum 1.25, gap 0.75   (0.5, 1]: 0.9 0.8 hits 1 0, conf sum 1.7, gap 0.7
    assert expected_calibration_error([0.9, 0.8, 0.3, 0.45, 0.5], [1, 0, 0, 1, 1], n_bins=2) == pytest.approx(1.45 / 5)


def test_bin_edges_go_to_the_lower_bin():
    assert bin_index(np.array([0.0, 0.1, 0.1000001, 0.3, 0.7, 1.0]), 10).tolist() == [0, 0, 1, 2, 6, 9]


def test_ece_extremes():
    assert expected_calibration_error([0.8] * 5, [1, 1, 1, 1, 0]) == pytest.approx(0.0)  # 80 percent sure, 80 percent right
    assert expected_calibration_error([1.0] * 3, [0, 0, 0]) == pytest.approx(1.0)  # sure and always wrong
    assert expected_calibration_error([0.95, 0.15], [1, 0], n_bins=1) == pytest.approx(0.05)  # one bin is just mean conf minus accuracy


def test_ece_rejects_bad_input():
    with pytest.raises(ValueError):
        expected_calibration_error([1.2], [1])
    with pytest.raises(ValueError):
        expected_calibration_error([0.5, 0.5], [1])
    with pytest.raises(ValueError):
        expected_calibration_error([], [])


def test_check_probabilities():
    check_probabilities(np.array([[0.2, 0.8], [0.5, 0.5]]))
    with pytest.raises(ValueError):
        check_probabilities(np.array([[0.2, 0.7]]))  # sums to 0.9
    with pytest.raises(ValueError):
        check_probabilities(np.array([[1.5, -0.5]]))  # sums to 1 but not probabilities
    with pytest.raises(ValueError):
        check_probabilities(np.array([0.5, 0.5]))  # one row needs to be 2d


def test_check_top_k():
    check_top_k([[("a", 0.6), ("b", 0.3), ("c", 0.1)], [("b", 0.5), ("a", 0.5)]])  # ties are fine
    with pytest.raises(ValueError):
        check_top_k([[("a", 0.3), ("b", 0.6)]])
    with pytest.raises(ValueError):
        check_top_k([[("a", 0.6), ("a", 0.3)]])
