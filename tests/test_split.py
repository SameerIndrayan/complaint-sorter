import pandas as pd
import pytest

from complaint_sorter.split import WINDOWS, Window, check_windows, describe, random_split, time_split


def frame():
    # 12 hand made complaints spread over the three default windows plus one too old and one too new
    dates = [
        "2019-12-31",  # before train, dropped
        "2020-01-01", "2021-05-05", "2022-08-08", "2023-06-30",  # train
        "2023-07-01", "2023-08-15", "2023-09-30",  # val
        "2023-10-01", "2023-12-24", "2024-02-09",  # test
        "2024-02-10",  # after test, dropped
    ]
    return pd.DataFrame({
        "complaint_id": range(1, 13),
        "date_received": dates,
        "product_class": ["a", "b"] * 6,
    })


def test_time_split_counts_and_edges():
    parts = time_split(frame())
    assert {k: len(v) for k, v in parts.items()} == {"train": 4, "val": 3, "test": 3}
    assert describe(parts)["train"] == {"rows": 4, "first": "2020-01-01", "last": "2023-06-30"}


def test_train_ends_before_test_starts_and_ids_do_not_repeat():
    parts = time_split(frame())
    assert parts["train"]["date_received"].max() < parts["val"]["date_received"].min()
    assert parts["val"]["date_received"].max() < parts["test"]["date_received"].min()
    ids = [set(p["complaint_id"]) for p in parts.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_overlapping_windows_are_rejected():
    bad = (Window("train", "2020-01-01", "2023-07-15"), Window("test", "2023-07-01", "2023-12-31"))
    with pytest.raises(ValueError):
        check_windows(bad)
    check_windows(WINDOWS)  # the defaults are fine


def test_random_split_keeps_sizes_and_is_disjoint():
    df = pd.DataFrame({"complaint_id": range(40), "date_received": ["2021-01-01"] * 40, "product_class": ["a", "b"] * 20})
    parts = random_split(df, {"train": 28, "val": 6, "test": 6}, "product_class", seed=3)
    assert [len(parts[k]) for k in ("train", "val", "test")] == [28, 6, 6]
    assert parts["test"]["product_class"].value_counts().to_dict() == {"a": 3, "b": 3}  # stratified
    all_ids = pd.concat(parts.values())["complaint_id"]
    assert all_ids.is_unique and len(all_ids) == 40
