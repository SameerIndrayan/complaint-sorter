import json
from pathlib import Path

import pandas as pd
import pytest

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.errors import (CAUSES, TAGS, cause_shares, draw_sample, heavy_redaction, issue_in_other_class,
                                     main, multi_product, near_duplicate_issue, predict, read_labels, strong_classes,
                                     summarise_labels, tag_frame, tag_rates, tag_row, taxonomy_drift, two_class_terms,
                                     wilson_interval)
from complaint_sorter.labels import CLASSES as ALL

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "docs/results/error_sample.csv"
JSON = ROOT / "docs/results/errors.json"


def test_strong_classes_on_hand_strings():
    assert strong_classes("The debt collector put it on my Equifax report") == {"debt_collection", "credit_reporting"}
    assert strong_classes("I sent $50 on Zelle from my checking account") == {"money_transfer", "checking_savings"}
    assert strong_classes("My Navient student loan") == {"student_loan"}
    assert strong_classes("I was charged a fee") == set()


def test_strong_classes_whole_words_only():
    assert strong_classes("they say I owe a debt after my treatment") == set()  # ebt in debt and atm in treatment do not count
    assert strong_classes("my EBT card was skimmed at the ATM") == {"prepaid_card", "checking_savings"}
    assert strong_classes("the mortgages were sold") == set()  # plural not in the list, whole words only
    assert strong_classes("CREDIT   REPORT") == {"credit_reporting"}  # case does not matter and the spaces are squashed first


def test_taxonomy_drift():
    seen = {"Credit card or prepaid card", "Debt collection"}
    assert taxonomy_drift("Credit card", seen)  # the 2022 split name was never seen in training
    assert not taxonomy_drift("Debt collection", seen)


def test_heavy_redaction_threshold_by_hand():
    assert heavy_redaction("XXXX XXXX paid me on XX/XX/XXXX")  # 3 of 6 tokens
    ten = "XXXX " + "word " * 9  # 1 of 10 tokens is exactly 0.10
    assert heavy_redaction(ten)
    assert not heavy_redaction(ten + "word")  # 1 of 11 is 0.091
    assert not heavy_redaction("")
    assert heavy_redaction("XXXX word word word", threshold=0.25)
    assert not heavy_redaction("XXXX word word word word", threshold=0.25)


def test_multi_product_needs_both_true_and_predicted_terms():
    text = "the collection agency keeps reporting it to TransUnion"
    assert multi_product(text, "debt_collection", "credit_reporting")
    assert multi_product(text, "credit_reporting", "debt_collection")
    assert not multi_product(text, "debt_collection", "mortgage")  # no mortgage words
    assert not multi_product(text, "debt_collection", "debt_collection")  # not an error
    assert not multi_product("TransUnion is wrong", "debt_collection", "credit_reporting")  # only the predicted side
    assert two_class_terms(text)
    assert not two_class_terms("TransUnion and Experian are wrong")  # two terms, one class


def test_near_duplicate_issue():
    report = "Incorrect information on your report"
    assert near_duplicate_issue(report, "credit_card", "credit_reporting")  # cfpb lets you file a report dispute under a card
    assert near_duplicate_issue(report, "credit_reporting", "mortgage")  # mortgage also has it
    assert not near_duplicate_issue(report, "credit_reporting", "debt_collection")  # debt collection has no report issues
    assert not near_duplicate_issue("Attempts to collect debt not owed", "debt_collection", "credit_reporting")
    assert not near_duplicate_issue(report, "credit_card", "credit_card")
    assert near_duplicate_issue("Fraud or scam", "money_transfer", "prepaid_card")
    assert issue_in_other_class(report, "credit_reporting")
    assert not issue_in_other_class("Attempts to collect debt not owed", "debt_collection")


def test_tag_row_all_four():
    tags = tag_row("XXXX the debt collector told Experian", "Debt collection", "Written notification about debt",
                   "debt_collection", "credit_reporting", {"Debt collection"})
    assert {t: tags[t] for t in TAGS} == {"taxonomy_drift": False, "heavy_redaction": True,  # 1 of 6 tokens
                                          "multi_product": True, "near_duplicate_issue": False}


def frame():
    return pd.DataFrame({
        "complaint_id": [1, 2, 3, 4],
        "date_received": ["2023-10-01"] * 4,
        "product": ["Credit card", "Debt collection", "Debt collection", "Credit card"],
        "issue": ["Incorrect information on your report", "Attempts to collect debt not owed",
                  "Attempts to collect debt not owed", "Getting a credit card"],
        "product_class": ["credit_card", "debt_collection", "debt_collection", "credit_card"],
        "narrative": ["Experian shows my credit card late", "XXXX XXXX called me", "the collection agency called",
                      "I applied for a credit card"],
    })


def test_tag_frame_and_rates_by_hand():
    t = tag_frame(frame(), ["credit_reporting", "credit_reporting", "debt_collection", "credit_card"],
                  [0.6, 0.5, 0.9, 0.8], {"Debt collection"})
    assert t["correct"].tolist() == [False, False, True, True]
    assert t["taxonomy_drift"].tolist() == [True, False, False, True]  # credit card unseen
    assert t["heavy_redaction"].tolist() == [False, True, False, False]  # 2 of 4 tokens
    assert t["multi_product"].tolist() == [True, False, False, False]  # card and experian, true and predicted
    assert t["near_duplicate_issue"].tolist() == [True, False, False, False]
    r = tag_rates(t)
    assert (r["errors"], r["correct"]) == (2, 2)
    assert r["tags"]["taxonomy_drift"] == {"errors_tagged": 1, "share_of_errors": 0.5}
    drift = r["base_tags"]["taxonomy_drift"]
    assert drift["rows"] == 2 and drift["error_rate_when_tagged"] == 0.5 and drift["error_rate_when_not"] == 0.5
    red = r["base_tags"]["heavy_redaction"]
    assert red["error_rate_when_tagged"] == 1.0 and red["error_rate_when_not"] == pytest.approx(1 / 3)
    assert r["errors_with_no_tag"] == 0
    assert r["errors_with_no_tag_except_drift"] == 0


def test_cause_shares_and_wilson_by_hand():
    s = cause_shares(["vague", "vague", "model_miss", "redaction"])
    assert s["vague"] == {"count": 2, "share": 0.5}
    assert s["both_products"] == {"count": 0, "share": 0.0}  # every group listed
    assert sum(v["count"] for v in s.values()) == 4
    with pytest.raises(ValueError):
        cause_shares(["not_a_cause"])
    lo, hi = wilson_interval(20, 100)  # p 0.2, centre 0.2111, half 0.0777
    assert (lo, hi) == pytest.approx((0.1334, 0.2888), abs=1e-4)
    assert wilson_interval(0, 100) == pytest.approx((0.0, 0.0370), abs=1e-4)  # upper is z^2 / (n + z^2)
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_read_labels_checks(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("complaint_id,cause,note\n1,vague,x\n2,,\n")
    assert read_labels(p)["cause"].tolist() == ["vague", ""]  # empty is not labelled yet
    p.write_text("complaint_id,cause,note\n1,typo,x\n")
    with pytest.raises(ValueError):
        read_labels(p)
    p.write_text("complaint_id,cause,note\n1,vague,x\n1,vague,y\n")
    with pytest.raises(ValueError):
        read_labels(p)


def test_draw_sample_is_fixed_and_sorted():
    errs = pd.DataFrame({"complaint_id": range(50, 0, -1)})
    a, b = draw_sample(errs, n=10, seed=0), draw_sample(errs, n=10, seed=0)
    assert a["complaint_id"].tolist() == b["complaint_id"].tolist()
    assert a["complaint_id"].is_monotonic_increasing
    with pytest.raises(ValueError):
        draw_sample(errs, n=51)


def test_committed_hand_labels():
    hand = read_labels(CSV)
    assert len(hand) == 100
    assert (hand["cause"] != "").all() and (hand["note"] != "").all()  # every row labelled with a reason
    assert (hand["true_class"] != hand["predicted"]).all()  # only errors
    shares = cause_shares(hand["cause"].tolist())
    saved = json.loads(JSON.read_text())["hand_labels"]
    assert saved["n"] == 100
    assert {c: v["count"] for c, v in saved["causes"].items()} == {c: v["count"] for c, v in shares.items()}  # json matches the csv
    assert set(saved["causes"]) == set(CAUSES)


def test_summarise_labels_cross_table():
    lab = pd.DataFrame({"complaint_id": [1, 2, 3], "true_class": ["a", "a", "b"], "predicted": ["b", "b", "a"],
                        "confidence": [0.3, 0.8, 0.6],
                        "cause": ["vague", "both_products", "both_products"],
                        "taxonomy_drift": [True, False, True], "heavy_redaction": [False, False, False],
                        "multi_product": [False, True, True], "near_duplicate_issue": [False, False, False]})
    s = summarise_labels(lab)
    assert s["cause_vs_tags"]["both_products"] == {"rows": 2, "taxonomy_drift": 1, "heavy_redaction": 0,
                                                   "multi_product": 2, "near_duplicate_issue": 0}
    assert s["top_swaps"][0] == {"true": "a", "predicted": "b", "count": 2, "causes": {"vague": 1, "both_products": 1}}
    assert s["causes"]["both_products"]["median_confidence"] == pytest.approx(0.7)  # median of 0.8 and 0.6
    assert s["causes"]["vague"]["median_confidence"] == 0.3
    assert s["causes"]["model_miss"]["median_confidence"] is None  # no rows


def test_main_on_the_extract_with_a_tiny_model(tmp_path):
    texts = [f"{c.replace('_', ' ')} complaint number {i}" for c in ALL for i in range(3)]
    model = TfidfBaseline(alpha=0.1).fit(texts, [c for c in ALL for _ in range(3)])
    model.save(tmp_path / "tfidf.joblib")
    from complaint_sorter.run import load_extract
    from complaint_sorter.split import time_split
    test = time_split(load_extract())["test"]
    pred, _ = predict(model, {"redaction_mode": "mask"}, test)
    acc = float((pd.Series(pred) == test["product_class"]).mean())
    (tmp_path / "run.json").write_text(json.dumps({"redaction_mode": "mask", "test": {"accuracy": acc}}))
    labels, out = tmp_path / "labels.csv", tmp_path / "errors.json"
    args = ["--models", "tfidf", "--model", str(tmp_path / "tfidf.joblib"), "--results", str(tmp_path / "run.json"),
            "--labels", str(labels), "--out", str(out)]
    main(args + ["--write-template"])
    sheet = pd.read_csv(labels, keep_default_na=False)
    assert len(sheet) == 100 and (sheet["cause"] == "").all()
    assert "hand_labels" not in json.loads(out.read_text())  # nothing labelled yet
    with pytest.raises(SystemExit):
        main(args + ["--write-template"])  # never overwrites hand labels
    sheet["cause"] = ["vague"] * 50 + ["model_miss"] * 50
    sheet.to_csv(labels, index=False)
    main(args)
    result = json.loads(out.read_text())
    assert result["n"] == 1190
    assert result["models"]["tfidf"]["errors"] == round((1 - acc) * 1190)
    assert result["hand_labels"]["causes"]["vague"]["share"] == 0.5
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"redaction_mode": "mask", "test": {"accuracy": acc + 0.01}}))
    with pytest.raises(SystemExit):
        main(["--models", "tfidf", "--model", str(tmp_path / "tfidf.joblib"), "--results", str(bad),
              "--labels", str(labels), "--out", str(out)])  # a model that does not match its run json stops
