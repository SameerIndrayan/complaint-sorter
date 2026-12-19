import json

import pandas as pd
import pytest

from complaint_sorter.labels import CLASSES
from complaint_sorter.ablation import ids_fingerprint
from complaint_sorter.run import load_extract
from complaint_sorter.split import random_split, time_split
from complaint_sorter.splitgap import accuracy_by_name_seen, main, split_gap, summarize_gap, unseen_name_share

SETTINGS = {"classifier": "logreg", "features": "word", "alpha": 0.25}  # cheap setting so the test stays quick


@pytest.fixture(scope="module")
def small():
    # 25 rows per class per window like test_run and test_ablation
    df = load_extract()
    window = pd.cut(pd.to_datetime(df["date_received"]),
                    pd.to_datetime(["2019-12-31", "2023-06-30", "2023-09-30", "2024-02-09"]), labels=False)
    return (df.assign(_w=window).groupby(["_w", "product_class"], group_keys=False)
            .head(25).drop(columns="_w").reset_index(drop=True))


@pytest.fixture(scope="module")
def result(small):
    return split_gap(small, SETTINGS, seeds=(0, 1), max_features=20_000)


def test_random_split_sizes_match_the_time_split(result, small):
    timed = time_split(small)
    want = {name: len(p) for name, p in timed.items()}
    assert result["sizes"] == want
    for seed, r in result["random"].items():
        got = {name: r["split"][name]["rows"] for name in ("train", "val", "test")}
        assert got == want  # same window sizes, only which complaints go where changes
        assert r["test"]["n"] == want["test"] and r["val"]["n"] == want["val"]


def test_random_split_uses_the_same_complaints_as_the_time_split(result, small):
    timed = time_split(small)
    all_time = set(pd.concat(timed.values())["complaint_id"])
    for r in result["random"].values():
        assert r["row_ids"]["test"] != result["time"]["row_ids"]["test"]  # really a different test set
    # the union of the random windows is the same pool, checked by rebuilding it
    pool = pd.concat(timed.values(), ignore_index=True)
    parts = random_split(pool, result["sizes"], "product_class", seed=0)
    assert set(pd.concat(parts.values())["complaint_id"]) == all_time
    assert ids_fingerprint(parts["test"]["complaint_id"]) == result["random"]["0"]["row_ids"]["test"]


def test_seeds_give_different_random_tests(result):
    assert result["random"]["0"]["row_ids"]["test"] != result["random"]["1"]["row_ids"]["test"]


def test_every_class_scored_on_both_splits(result):
    for r in [result["time"], *result["random"].values()]:
        f1 = r["test"]["per_class_f1"]
        assert list(f1) == list(CLASSES)
        assert r["test"]["macro_f1"] == pytest.approx(sum(f1.values()) / len(f1))


def test_summary_hand_computed():
    # time test macro f1 0.70, random runs 0.80 and 0.84, so mean 0.82 gap +0.12 smallest gap +0.10
    fake = {"time": {w: {"macro_f1": 0.70, "accuracy": 0.5, "top3_accuracy": 0.9} for w in ("val", "test")},
            "random": {"0": {w: {"macro_f1": 0.80, "accuracy": 0.6, "top3_accuracy": 0.9} for w in ("val", "test")},
                       "1": {w: {"macro_f1": 0.84, "accuracy": 0.6, "top3_accuracy": 0.9} for w in ("val", "test")}}}
    g = summarize_gap(fake)["test_macro_f1"]
    assert g["random_mean"] == pytest.approx(0.82)
    assert g["gap"] == pytest.approx(0.12)
    assert g["gap_min"] == pytest.approx(0.10)
    assert g["random_sd"] == pytest.approx(0.028284, abs=1e-6)  # sd of 0.80 and 0.84 is 0.04 / sqrt 2
    assert summarize_gap(fake)["test_top3_accuracy"]["gap"] == pytest.approx(0.0)


def test_unseen_name_share_hand_counted():
    train = pd.DataFrame({"product": ["Credit card or prepaid card", "Mortgage"]})
    test = pd.DataFrame({"product": ["Credit card", "Mortgage", "Prepaid card", "Mortgage"]})
    assert unseen_name_share(train, test) == pytest.approx(2 / 4)  # credit card and prepaid card are new names


def test_accuracy_by_name_seen_hand_counted():
    train = pd.DataFrame({"product": ["Credit card or prepaid card", "Mortgage"]})
    test = pd.DataFrame({"product": ["Credit card", "Mortgage", "Prepaid card", "Mortgage"],
                         "product_class": ["credit_card", "mortgage", "prepaid_card", "mortgage"]})
    pred = ["credit_card", "mortgage", "credit_card", "credit_card"]  # new names 1 of 2 right, seen names 1 of 2 right
    got = accuracy_by_name_seen(train, test, pred)
    assert got == {"seen_name": {"n": 2, "accuracy": 0.5}, "new_name": {"n": 2, "accuracy": 0.5}}
    got = accuracy_by_name_seen(test, test, test["product_class"].to_numpy())
    assert got["new_name"] == {"n": 0, "accuracy": None}  # nothing new when train has every name


def test_time_test_has_unseen_names_random_does_not(result):
    # the 2023 rename puts new product names in the time test window, a random split leaks them into train
    assert result["time"]["test_unseen_product_name_share"] > 0
    for r in result["random"].values():
        assert r["test_unseen_product_name_share"] < result["time"]["test_unseen_product_name_share"]


def test_main_writes_json(tmp_path, small):
    data = tmp_path / "small.csv.gz"
    small.drop(columns="product_class").to_csv(data, index=False)
    tuning = tmp_path / "tuning.json"
    tuning.write_text(json.dumps({"best": SETTINGS}))
    out = tmp_path / "gap.json"
    main(["--data", str(data), "--tuning", str(tuning), "--seeds", "0", "--out", str(out)])
    saved = json.loads(out.read_text())
    assert saved["settings"] == SETTINGS
    assert list(saved["random"]) == ["0"]
    g = saved["summary"]["test_macro_f1"]
    assert g["gap"] == pytest.approx(saved["random"]["0"]["test"]["macro_f1"] - saved["time"]["test"]["macro_f1"])
