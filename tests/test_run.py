import pandas as pd
import pytest

from complaint_sorter.labels import CLASSES
from complaint_sorter.run import format_table, load_extract, train_and_evaluate


@pytest.fixture(scope="module")
def extract():
    return load_extract()


def test_extract_is_clean(extract):
    assert extract["complaint_id"].is_unique
    assert extract["narrative"].str.len().min() > 0
    assert set(extract["product_class"]) == set(CLASSES)
    assert extract["date_received"].min() >= "2020-01-01"
    assert extract["date_received"].max() <= "2024-02-09"


def test_extract_has_both_old_and_new_product_names(extract):
    # the 2023 cfpb rename is inside the data, that is the drift we want to study
    names = set(extract["product"])
    assert "Credit card or prepaid card" in names and "Credit card" in names
    assert "Credit reporting, credit repair services, or other personal consumer reports" in names
    assert "Credit reporting or other personal consumer reports" in names


@pytest.fixture(scope="module")
def small_run(extract):
    # 25 rows per class per window keeps this test quick
    d = extract["date_received"]
    window = pd.cut(pd.to_datetime(d), pd.to_datetime(["2019-12-31", "2023-06-30", "2023-09-30", "2024-02-09"]), labels=False)
    small = (extract.assign(_w=window).groupby(["_w", "product_class"], group_keys=False)
             .head(25).drop(columns="_w"))
    return train_and_evaluate(small, mode="mask", max_features=20_000)


def test_small_run_scores_well_above_chance(small_run):
    _, result = small_run
    assert result["split"]["test"]["rows"] == result["test"]["n"]
    assert result["split"]["train"]["last"] < result["split"]["test"]["first"]
    assert 0.3 < result["test"]["macro_f1"] <= 1.0  # chance with 10 balanced classes is about 0.1
    assert result["test"]["top3_accuracy"] >= result["test"]["accuracy"]


def test_format_table_has_every_class(small_run):
    _, result = small_run
    table = format_table(result)
    for c in CLASSES:
        assert f"| {c} |" in table
    assert table.splitlines()[-1].startswith("| macro f1 |")
