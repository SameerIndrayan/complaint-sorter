import json

import pandas as pd
import pytest

from complaint_sorter import fetch, run
from complaint_sorter.labels import CLASSES

# one raw cfpb product name and issue per class, plus words only that class uses
RAW = {
    "credit_reporting": ("Credit reporting or other personal consumer reports", "Incorrect information on your report", "equifax report bureau dispute"),
    "debt_collection": ("Debt collection", "Attempts to collect debt not owed", "collector called debt owed"),
    "credit_card": ("Credit card", "Problem with a purchase shown on your statement", "card statement purchase charge"),
    "prepaid_card": ("Prepaid card", "Managing, opening, or closing account", "prepaid gift card balance"),
    "checking_savings": ("Checking or savings account", "Managing an account", "checking account overdraft branch"),
    "mortgage": ("Mortgage", "Trouble during payment process", "mortgage escrow servicer home"),
    "student_loan": ("Student loan", "Dealing with your lender or servicer", "student loan navient forgiveness"),
    "vehicle_loan": ("Vehicle loan or lease", "Managing the loan or lease", "car lease dealer vehicle"),
    "personal_loan": ("Payday loan, title loan, personal loan, or advance loan", "Charged fees or interest you didn't expect", "payday lender title advance"),
    "money_transfer": ("Money transfer, virtual currency, or money service", "Fraud or scam", "zelle transfer wire sent"),
}
DATES = ["2021-05-01"] * 6 + ["2023-08-01"] * 2 + ["2023-11-01"] * 3  # 6 train, 2 val, 3 test per class


def raw_rows(skew: int = 0) -> pd.DataFrame:
    rows, cid = [], 1
    for cls, (product, issue, words) in RAW.items():
        extra = skew if cls == "credit_reporting" else 0  # credit reporting gets more test rows, like the real stream
        for j, date in enumerate(DATES + ["2023-12-01"] * extra):
            rows.append({"Complaint ID": cid, "Date received": date, "Product": product, "Sub-product": None,
                         "Issue": issue, "Sub-issue": None,
                         "Consumer complaint narrative": f"my {words} problem number {j} again {words}",
                         "Company": "Bank", "State": "CA"})
            cid += 1
    rows.append({**rows[0], "Complaint ID": 999, "Product": "Debt or credit management"})  # no class, must be dropped
    rows.append({**rows[0], "Complaint ID": 998, "Date received": "2019-12-31"})  # before the train window
    return pd.DataFrame(rows)


@pytest.fixture()
def shards(tmp_path):
    raw = raw_rows(skew=4)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw.iloc[:60].to_parquet(raw_dir / "has-text-00000.parquet")  # two shards so the loader has to join them
    raw.iloc[60:].to_parquet(raw_dir / "has-text-00001.parquet")
    return raw_dir, raw


def test_load_full_keeps_every_classed_row_in_the_windows(shards):
    raw_dir, raw = shards
    df = run.load_full(raw_dir)
    assert len(df) == 10 * 11 + 4  # 11 per class plus 4 extra credit reporting, the unclassed and 2019 rows are gone
    assert 999 not in set(df["complaint_id"]) and 998 not in set(df["complaint_id"])
    counts = run.class_counts(df)
    assert counts["train"] == {c: 6 for c in CLASSES}
    assert counts["val"] == {c: 2 for c in CLASSES}
    assert counts["test"] == {c: (7 if c == "credit_reporting" else 3) for c in CLASSES}  # 3 plus the 4 skew rows


def test_load_full_says_what_to_run_when_no_shards(tmp_path):
    with pytest.raises(FileNotFoundError, match="complaint_sorter.fetch"):
        run.load_full(tmp_path)


def test_issue_grid_is_one_setting_on_full_data(tmp_path):
    chosen = tmp_path / "issue.json"
    chosen.write_text(json.dumps({"chosen": {"alpha": 0.5, "class_weight": None, "features": "word+char"}}))
    assert run.issue_grid(False, chosen) == run.ISSUE_GRID
    assert run.issue_grid(True, chosen) == [{"alpha": 0.5, "class_weight": None}]
    assert run.issue_grid(True, tmp_path / "missing.json") == run.ISSUE_GRID  # nothing to reuse, search again


def test_full_and_extract_write_to_different_places():
    assert set(run.PATHS["full"].values()).isdisjoint(run.PATHS["extract"].values())
    assert all("/full/" in p for p in run.PATHS["full"].values())


def test_main_full_writes_labelled_results(shards, tmp_path):
    raw_dir, raw = shards
    extract = fetch.clean_frame(raw)  # a fake extract, every second complaint of the shards
    extract = extract[extract["complaint_id"] % 2 == 0]
    extract.to_csv(tmp_path / "extract.csv.gz", index=False)
    out = tmp_path / "out"
    chosen = tmp_path / "issue_extract.json"
    chosen.write_text(json.dumps({"chosen": {"alpha": 0.25, "class_weight": "balanced"}}))
    run.main(["--full", "--raw-dir", str(raw_dir), "--data", str(tmp_path / "extract.csv.gz"),
              "--issue-chosen", str(chosen),
              "--tuning", str(tmp_path / "none.json"), "--classifier", "logreg", "--max-train-rows", "50",
              "--model-out", str(out / "m.joblib"), "--results", str(out / "p.json"),
              "--issue-model-out", str(out / "i.joblib"), "--issue-results", str(out / "i.json")])
    product = json.loads((out / "p.json").read_text())
    issue = json.loads((out / "i.json").read_text())
    assert product["dataset"] == issue["dataset"] == "full"
    assert product["class_mix"] == "natural"
    assert product["split"]["train"]["rows"] == 50 and product["split"]["test"]["rows"] == 34  # 60 train rows capped at 50
    assert sum(product["class_counts_available"]["train"].values()) == 60
    assert product["max_train_rows"] == 50
    assert product["test"]["n"] == 34
    even = 17  # even ids in the test window, 3 credit reporting (10 12 14) then 2 1 2 1 2 1 2 1 2 for the other nine classes
    comp = product["comparisons"]
    assert comp["full_model_on_extract_test_rows"]["n"] == even  # only the test rows the extract also has
    assert comp["extract_model_on_full_test"]["n"] == 34
    assert comp["extract_model_on_extract_test"]["n"] == even
    assert product["total_seconds"] >= product["train_seconds"] > 0
    assert product["peak_memory_gb"] > 0
    assert issue["grid"][0]["alpha"] == 0.25 and len(issue["grid"]) == 1  # reused the extract pick, no search
    assert issue["test"]["true_product"]["n"] == 34  # every fixture issue maps to a stable issue


def test_cap_train_cuts_only_the_train_window(shards):
    raw_dir, _ = shards
    df = run.load_full(raw_dir)
    capped = run.cap_train(df, 20, seed=0)
    before, after = run.class_counts(df), run.class_counts(capped)
    assert sum(after["train"].values()) == 20  # 60 train rows down to 20
    assert after["val"] == before["val"] and after["test"] == before["test"]  # scoring windows untouched
    assert run.cap_train(df, 20, seed=0)["complaint_id"].tolist() == capped["complaint_id"].tolist()  # same seed same rows
    assert run.cap_train(df, 60) is df and run.cap_train(df, None) is df  # cap at or above the rows does nothing


def test_committed_full_results_are_labelled_and_consistent():
    product = json.loads(open("docs/results/full/baseline_product.json").read())
    issue = json.loads(open("docs/results/full/issue_model.json").read())
    extract = json.loads(open("docs/results/baseline_product.json").read())
    assert product["dataset"] == issue["dataset"] == "full" and product["class_mix"] == "natural"
    assert "dataset" not in extract  # extract results stay unlabelled and untouched
    for window in ("train", "val", "test"):
        assert sum(product["class_counts"][window].values()) == product["split"][window]["rows"]
    assert product["split"]["train"]["rows"] == product["max_train_rows"] == 300_000
    assert product["class_counts"]["test"] == product["class_counts_available"]["test"]  # test never capped
    assert product["test"]["n"] == 118_944
    comp = product["comparisons"]
    assert comp["full_model_on_extract_test_rows"]["n"] == extract["test"]["n"] == 1190
    assert comp["extract_model_on_extract_test"]["macro_f1"] == pytest.approx(extract["test"]["macro_f1"])  # retrained extract model is the committed one
