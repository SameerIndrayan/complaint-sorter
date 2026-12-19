import json

import pandas as pd
import pytest

import complaint_sorter.tune as tune_mod
from complaint_sorter.run import choose_settings, load_extract, train_and_evaluate
from complaint_sorter.tune import default_grid, load_best, pick_best, tune

SMALL_GRID = [
    {"classifier": "logreg", "features": "word+char", "alpha": 0.25},
    {"classifier": "svm_calibrated", "features": "word", "alpha": 1.0},
]
POISON = "poisonedtestrow"


@pytest.fixture(scope="module")
def small():
    # 25 rows per class per window, same cut as test_run so it stays quick
    df = load_extract()
    window = pd.cut(pd.to_datetime(df["date_received"]),
                    pd.to_datetime(["2019-12-31", "2023-06-30", "2023-09-30", "2024-02-09"]), labels=["train", "val", "test"])
    return (df.assign(_w=window).groupby(["_w", "product_class"], group_keys=False, observed=True)
            .head(25).reset_index(drop=True))


def test_default_grid_covers_every_combination():
    grid = default_grid()
    assert len(grid) == 2 * 2 * 5  # two classifiers, two feature sets, five alphas each
    assert {(g["classifier"], g["features"]) for g in grid} == {
        ("logreg", "word"), ("logreg", "word+char"), ("svm_calibrated", "word"), ("svm_calibrated", "word+char")}
    assert {"classifier": "logreg", "features": "word+char", "alpha": 0.25} in grid  # the old fixed setting is in the race


def test_pick_best_takes_highest_and_first_on_tie():
    rows = [{"name": "a", "val_macro_f1": 0.70}, {"name": "b", "val_macro_f1": 0.75},
            {"name": "c", "val_macro_f1": 0.75}, {"name": "d", "val_macro_f1": 0.60}]
    assert pick_best(rows)["name"] == "b"


def test_tuning_never_touches_the_test_window(small, monkeypatch):
    is_test = small["_w"] == "test"
    assert is_test.sum() > 0
    poisoned = small.copy()
    poisoned.loc[is_test, "narrative"] = POISON  # a word that is nowhere else
    poisoned.loc[is_test, "product_class"] = "not_a_class"  # evaluate raises a keyerror if this is ever scored

    seen = []
    real_clean = tune_mod.clean_text
    monkeypatch.setattr(tune_mod, "clean_text", lambda t, m: seen.append(t) or real_clean(t, m))  # record every text tuning reads
    with_test = tune(poisoned.drop(columns="_w"), grid=SMALL_GRID, max_features=20_000)
    assert seen and POISON not in seen
    assert with_test["windows_used"] == ["train", "val"]
    assert "test" not in with_test["split"]

    without_test = tune(small[~is_test].drop(columns="_w"), grid=SMALL_GRID, max_features=20_000)
    assert [r["val_macro_f1"] for r in with_test["settings"]] == [r["val_macro_f1"] for r in without_test["settings"]]


def test_tune_scores_match_the_full_pipeline(small):
    # tune shares one fitted vectorizer across settings, the scores must equal a plain fit and score
    res = tune(small.drop(columns="_w"), grid=SMALL_GRID, max_features=20_000)
    for row in res["settings"]:
        _, full = train_and_evaluate(small.drop(columns="_w"), max_features=20_000, alpha=row["alpha"],
                                     features=row["features"], classifier=row["classifier"])
        assert row["val_macro_f1"] == pytest.approx(full["val"]["macro_f1"], abs=1e-12)
        assert row["val_top3_accuracy"] == pytest.approx(full["val"]["top3_accuracy"], abs=1e-12)
        assert full["model"] == f"tfidf_{row['classifier']}"
    assert res["best"] == {k: pick_best(res["settings"])[k] for k in ("classifier", "features", "alpha")}


def test_choose_settings_reads_tuning_and_flags_win(tmp_path):
    missing = tmp_path / "none.json"
    assert load_best(missing) is None
    assert choose_settings(missing) == ({"classifier": "logreg", "features": "word+char", "alpha": 0.25}, "default")

    path = tmp_path / "tuning.json"
    path.write_text(json.dumps({"best": {"classifier": "svm_calibrated", "features": "word", "alpha": 2.0}}))
    assert choose_settings(path) == ({"classifier": "svm_calibrated", "features": "word", "alpha": 2.0}, str(path))
    settings, source = choose_settings(path, alpha=0.5)
    assert settings == {"classifier": "svm_calibrated", "features": "word", "alpha": 0.5}
    assert source.endswith("with command line overrides")
