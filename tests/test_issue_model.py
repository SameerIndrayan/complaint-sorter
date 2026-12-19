import numpy as np
import pandas as pd
import pytest

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.issue_model import (IssueRouter, evaluate_router, format_issue_table, issue_scores,
                                          train_and_evaluate_issues)
from complaint_sorter.run import load_extract

# hand written fixture, two products with two issues each and one product with a single issue
ROWS = [
    ("debt_collection", "debt_not_owed", "Attempts to collect debt not owed", "collector says i owe a debt that is not mine"),
    ("debt_collection", "debt_not_owed", "Attempts to collect debt not owed", "this debt is not mine and was paid off already"),
    ("debt_collection", "debt_not_owed", "Cont'd attempts collect debt not owed", "they try to collect a debt i never owed"),
    ("debt_collection", "communication_tactics", "Communication tactics", "collector calls me ten times a day at work"),
    ("debt_collection", "communication_tactics", "Communication tactics", "they keep calling my phone every day and night"),
    ("debt_collection", "communication_tactics", "Electronic communications", "collector sends texts and calls every day"),
    ("mortgage", "payment_process", "Trouble during payment process", "servicer lost my escrow payment and charged a late fee"),
    ("mortgage", "payment_process", "Trouble during payment process", "my payment was applied late and escrow is short"),
    ("mortgage", "payment_process", "Trouble during payment process", "escrow account payment was misapplied by servicer"),
    ("mortgage", "struggling_to_pay", "Struggling to pay mortgage", "lost my job and asked for a loan modification"),
    ("mortgage", "struggling_to_pay", "Struggling to pay mortgage", "foreclosure started while my modification was pending"),
    ("mortgage", "struggling_to_pay", "Struggling to pay mortgage", "forbearance ended and they started foreclosure"),
    ("student_loan", "dealing_with_servicer", "Dealing with your lender or servicer", "student loan servicer lost my forms"),
]
FIX = pd.DataFrame(ROWS, columns=["product_class", "issue_class", "issue", "text"])


@pytest.fixture(scope="module")
def router():
    return IssueRouter(alpha=0.1).fit(FIX["text"], FIX["product_class"], FIX["issue_class"], FIX["issue"])


def test_one_model_per_product_and_a_constant_for_one_issue(router):
    assert router.products == ["debt_collection", "mortgage", "student_loan"]
    assert isinstance(router.models["debt_collection"], TfidfBaseline)
    assert isinstance(router.models["mortgage"], TfidfBaseline)
    assert router.models["student_loan"] == "dealing_with_servicer"  # only one issue, nothing to learn
    assert router.models["mortgage"].classes == ["payment_process", "struggling_to_pay"]  # mortgage model never sees debt issues


def test_learns_the_fixture_inside_each_product(router):
    ranked = router.top_k(FIX["text"].tolist(), FIX["product_class"].tolist(), k=3)
    assert [r[0][0] for r in ranked] == FIX["issue_class"].tolist()
    for r in ranked:
        assert np.isclose(sum(p for _, p in r), 1.0)  # each product model has at most 2 issues so top-3 is all of them
        assert [p for _, p in r] == sorted([p for _, p in r], reverse=True)


def test_new_text_and_unknown_product(router):
    out = router.top_k(["they started foreclosure on my house", "collector calls every day", "anything"],
                       ["mortgage", "debt_collection", "vehicle_loan"])
    assert out[0][0][0] == "struggling_to_pay"
    assert out[1][0][0] == "communication_tactics"
    assert out[2] == []  # no vehicle loan model, no guess


def test_display_name_is_most_used_raw_name(router):
    assert router.display("debt_collection", "debt_not_owed") == "Attempts to collect debt not owed"  # 2 rows vs 1 for the old name
    assert router.display("debt_collection", "communication_tactics") == "Communication tactics"
    assert router.display("mortgage", "made_up_issue") == "Made up issue"


def test_majority_baseline_counts(router):
    assert router.majority("mortgage", 3) in (["payment_process", "struggling_to_pay"], ["struggling_to_pay", "payment_process"])
    assert router.majority("student_loan", 1) == ["dealing_with_servicer"]
    assert router.majority("vehicle_loan", 1) == []


def test_issue_scores_by_hand(router):
    texts = ["they started foreclosure on my house",  # mortgage struggling, easy
             "escrow payment charged a late fee",  # mortgage payment, easy
             "collector calls every day",  # debt communication, easy
             "student loan servicer lost my forms"]  # student loan, constant model
    true_p = ["mortgage", "mortgage", "debt_collection", "student_loan"]
    true_i = ["struggling_to_pay", "payment_process", "communication_tactics", "dealing_with_servicer"]
    with_true = issue_scores(router, texts, true_p, true_i)
    assert with_true["n"] == 4 and with_true["top1_accuracy"] == 1.0 and with_true["top3_accuracy"] == 1.0
    assert with_true["product_accuracy"] == 1.0
    # route row 1 to debt collection and row 3 to mortgage, both become misses even at top-3
    routed = ["mortgage", "debt_collection", "debt_collection", "mortgage"]
    with_pred = issue_scores(router, texts, true_p, true_i, routed)
    assert with_pred["top1_accuracy"] == 0.5 and with_pred["top3_accuracy"] == 0.5
    assert with_pred["product_accuracy"] == 0.5
    assert with_pred["top1_given_product_right"] == 1.0  # both rows with the right product got the right issue
    assert with_pred["per_product"]["student_loan"]["majority_top1_accuracy"] == 0.0  # routed to mortgage, so no baseline hit either
    assert with_true["per_product"]["student_loan"]["majority_top1_accuracy"] == 1.0
    assert with_pred["per_product"]["mortgage"]["top1_accuracy"] == 0.5
    assert with_pred["per_product"]["student_loan"]["top1_accuracy"] == 0.0


def test_unseen_issue_is_counted_and_never_right(router):
    part = pd.DataFrame({"text": ["car was repossessed", "collector calls every day"],
                         "product_class": ["mortgage", "debt_collection"],
                         "issue_class": ["repossession", "communication_tactics"]})
    out = evaluate_router(router, part)
    assert out["unseen_issue_rows"] == 1
    assert out["true_product"]["top3_accuracy"] == 0.5


@pytest.fixture(scope="module")
def small_issue_run():
    # 40 rows per class per window from the real extract, one grid point to keep it quick
    ext = load_extract()
    window = pd.cut(pd.to_datetime(ext["date_received"]),
                    pd.to_datetime(["2019-12-31", "2023-06-30", "2023-09-30", "2024-02-09"]), labels=False)
    small = ext.assign(_w=window).groupby(["_w", "product_class"], group_keys=False).head(40).drop(columns="_w")
    product = TfidfBaseline(alpha=0.25, max_features=20_000).fit(
        small["narrative"].tolist(), small["product_class"].tolist())  # raw text is fine for this check
    grid = [{"alpha": 0.25, "class_weight": "balanced"}, {"alpha": 0.25, "class_weight": None}]
    return train_and_evaluate_issues(small, product, grid=grid, max_features=20_000)


def test_small_real_run_shapes_and_bounds(small_issue_run):
    router, result = small_issue_run
    assert len(router.products) == 10
    assert len(result["grid"]) == 2
    best = max(result["grid"], key=lambda g: g["val_top1_accuracy"])
    assert result["chosen"]["class_weight"] == best["class_weight"]
    for w in ("val", "test"):
        t, p = result[w]["true_product"], result[w]["predicted_product"]
        assert t["n"] == p["n"] and t["n"] > 0
        assert t["top1_accuracy"] <= t["top3_accuracy"]
        assert p["top1_accuracy"] <= t["top1_accuracy"]  # a predicted product hit is always a true product hit too
        assert p["top3_accuracy"] <= t["top3_accuracy"]
        assert p["top3_accuracy"] <= p["product_accuracy"]  # wrong product caps the routed score
        assert p["majority_top3_accuracy"] <= t["majority_top3_accuracy"]
        assert t["top1_accuracy"] > 0.3  # issues per product are 4 to 13, so this is well above guessing
    assert "| all |" in format_issue_table(result)
