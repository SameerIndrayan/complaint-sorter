import json

import pandas as pd
import pytest

from complaint_sorter.ablation import ablation, ids_fingerprint, main, paired_counts, placeholder_rate
from complaint_sorter.clean import MODES
from complaint_sorter.labels import CLASSES
from complaint_sorter.run import load_extract, train_and_evaluate
from complaint_sorter.split import time_split

SETTINGS = {"classifier": "logreg", "features": "word", "alpha": 0.25}  # cheap setting so the test stays quick


@pytest.fixture(scope="module")
def small():
    # 25 rows per class per window like test_run
    df = load_extract()
    window = pd.cut(pd.to_datetime(df["date_received"]),
                    pd.to_datetime(["2019-12-31", "2023-06-30", "2023-09-30", "2024-02-09"]), labels=False)
    return (df.assign(_w=window).groupby(["_w", "product_class"], group_keys=False)
            .head(25).drop(columns="_w").reset_index(drop=True))


@pytest.fixture(scope="module")
def result(small):
    return ablation(small, SETTINGS, max_features=20_000)


def test_fingerprint_ignores_order_and_sees_one_changed_id():
    assert ids_fingerprint([3, 1, 2]) == ids_fingerprint([1, 2, 3])
    assert ids_fingerprint([1, 2, 3]) != ids_fingerprint([1, 2, 4])
    assert ids_fingerprint([1, 2]) != ids_fingerprint([1, 2, 3])


def test_placeholder_rate_hand_counted():
    texts = ["paid XXXX on XX/XX/2023", "no redaction here", "Xbox is not one", "card ending XXXX", None]
    assert placeholder_rate(texts) == pytest.approx(2 / 4)  # none is skipped, 2 of the 4 real texts have XX
    assert placeholder_rate([]) == 0.0


def test_paired_counts_hand_counted():
    truth = ["a", "a", "b", "b", "c", "c"]
    mask = ["a", "b", "b", "a", "c", "a"]  # right on rows 0 2 4
    keep = ["a", "a", "c", "b", "c", "b"]  # right on rows 0 1 3 4
    # only mask right: row 2, only keep right: rows 1 and 3, labels differ on rows 1 2 3 5
    assert paired_counts(truth, mask, keep) == {"only_first_right": 1, "only_second_right": 2, "prediction_changed": 4}


def test_three_modes_use_identical_rows(result, small):
    assert set(result["modes"]) == set(MODES)
    parts = time_split(small)
    for name, p in parts.items():
        expected = ids_fingerprint(p["complaint_id"])
        for mode in MODES:
            assert result["modes"][mode]["row_ids"][name] == expected  # same complaints in every window for every mode
            assert result["modes"][mode]["split"][name]["rows"] == len(p)
    for mode in MODES:
        assert result["modes"][mode]["test"]["n"] == len(parts["test"])


def test_modes_really_change_the_text(result):
    # keep leaves xxxx as a word, mask swaps in its own tokens, drop removes them, so vocabularies differ
    sizes = {m: result["modes"][m]["train_vocab_word"] for m in MODES}
    assert len(set(sizes.values())) == 3


def test_every_class_has_an_f1_in_every_mode(result):
    for mode in MODES:
        for window in ("val", "test"):
            f1 = result["modes"][mode][window]["per_class_f1"]
            assert list(f1) == list(CLASSES)
            assert result["modes"][mode][window]["macro_f1"] == pytest.approx(sum(f1.values()) / len(f1))
    assert set(result["test_vs_mask"]) == {"keep", "drop"}


def test_mask_mode_matches_the_normal_run(result, small):
    # the ablation must score mask exactly like run.py does
    _, full = train_and_evaluate(small, mode="mask", max_features=20_000, **SETTINGS)
    assert result["modes"]["mask"]["test"]["macro_f1"] == pytest.approx(full["test"]["macro_f1"], abs=1e-12)
    assert result["modes"]["mask"]["val"]["macro_f1"] == pytest.approx(full["val"]["macro_f1"], abs=1e-12)


def test_main_writes_json(tmp_path, small):
    data = tmp_path / "small.csv.gz"
    small.drop(columns="product_class").to_csv(data, index=False)
    tuning = tmp_path / "tuning.json"
    tuning.write_text(json.dumps({"best": SETTINGS}))
    out = tmp_path / "ablation.json"
    main(["--data", str(data), "--tuning", str(tuning), "--out", str(out)])
    saved = json.loads(out.read_text())
    assert saved["settings"] == SETTINGS
    assert set(saved["modes"]) == set(MODES)
