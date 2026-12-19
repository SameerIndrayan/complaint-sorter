import json

import pandas as pd

from complaint_sorter.issues import coverage, drift, main, unseen_share


def frame(rows):
    return pd.DataFrame(rows, columns=["date_received", "product_class", "issue", "issue_class"])


def test_coverage_counts_by_hand():
    df = frame([
        ("2021-01-01", "debt_collection", "Attempts to collect debt not owed", "debt_not_owed"),
        ("2021-01-02", "debt_collection", "Cont'd attempts collect debt not owed", "debt_not_owed"),
        ("2021-01-03", "credit_card", "Fees or interest", "fees_interest"),
        ("2021-01-04", "credit_card", "Transaction issue", None),
    ])
    out = coverage(df)
    assert out["rows"] == 4 and out["rows_dropped"] == 1 and out["drop_share"] == 0.25
    assert out["per_class"]["debt_collection"] == {"rows": 2, "rows_dropped": 0, "raw_issue_names": 2, "stable_issues": 1}
    assert out["per_class"]["credit_card"] == {"rows": 2, "rows_dropped": 1, "raw_issue_names": 2, "stable_issues": 1}


def test_unseen_share_by_hand():
    train = frame([
        ("2021-01-01", "vehicle_loan", "Struggling to pay your loan", "struggling_to_pay"),
        ("2021-01-02", "mortgage", "Closing on a mortgage", "closing"),
    ])
    test = frame([
        ("2023-11-01", "vehicle_loan", "Repossession", "struggling_to_pay"),  # new name, old stable issue
        ("2023-11-02", "vehicle_loan", "Struggling to pay your loan", "struggling_to_pay"),
        ("2023-11-03", "mortgage", "Struggling to pay mortgage", "struggling_to_pay"),  # seen issue id but not in this product
        ("2023-11-04", "credit_card", "Transaction issue", None),  # dropped, left out
    ])
    raw = unseen_share(train, test, "issue")
    assert raw["rows"] == 3 and raw["unseen_rows"] == 2
    assert raw["unseen_pairs"] == ["mortgage | Struggling to pay mortgage", "vehicle_loan | Repossession"]
    stable = unseen_share(train, test, "issue_class")
    assert stable["unseen_rows"] == 1 and stable["unseen_pairs"] == ["mortgage | struggling_to_pay"]


def test_drift_uses_the_time_windows():
    df = frame([
        ("2022-05-01", "debt_collection", "Communication tactics", "communication_tactics"),
        ("2023-08-01", "debt_collection", "Communication tactics", "communication_tactics"),
        ("2023-12-01", "debt_collection", "Electronic communications", "communication_tactics"),
        ("2023-12-02", "debt_collection", "Communication tactics", "communication_tactics"),
    ])
    out = drift(df)
    assert out["val"]["raw_issue"]["unseen_rows"] == 0
    assert out["test"]["raw_issue"]["unseen_share"] == 0.5
    assert out["test"]["stable_issue"]["unseen_rows"] == 0


def test_main_on_the_extract(tmp_path):
    out = tmp_path / "issue_labels.json"
    main(["--out", str(out)])
    r = json.loads(out.read_text())
    assert r["extract"]["rows"] == 10190 and r["extract"]["rows_dropped"] == 0
    assert r["table"]["raw_pairs"] == 236
    assert "full_export" not in r  # only with --raw-dir
    t = r["drift"]["test"]
    assert t["stable_issue"]["unseen_rows"] < t["raw_issue"]["unseen_rows"]  # the table closes most of the rename gap
