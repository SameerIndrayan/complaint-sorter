"""the worked example page, every number checked against arithmetic done on paper"""

import math
from pathlib import Path

import numpy as np
import pytest

from complaint_sorter import worked_example as we

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "WORKED_EXAMPLE.md"


@pytest.fixture(scope="module")
def r():
    return we.compute()  # one fit for the whole file, it is 9 complaints so it is quick anyway


def test_cleaning_by_hand(r):
    assert r["cleaned"] == "_redacted_ collection agency called on _date_ about a debt of _amount_ I do not owe"  # two XXXX become one
    assert len(r["tokens"]) == 25  # 13 words once i and a are gone, plus 12 neighbour pairs


def test_vocab_drops_by_hand(r):
    assert len(r["rows"]) == 11
    assert {"called", "debt of", "_redacted_", "_date_", "_amount_"} <= set(r["dropped"])  # called is in 1 training text, the rest in 0
    assert {row["term"]: row["df"] for row in r["rows"] if row["df"] == 3} == {"debt": 3, "not": 3}  # every other term has df 2
    assert {row["df"] for row in r["rows"]} == {2, 3}


def test_idf_by_hand(r):
    idf = {row["df"]: row["idf"] for row in r["rows"]}
    assert idf[2] == pytest.approx(math.log(10 / 3) + 1)  # ln(3.3333) + 1 = 2.2040
    assert idf[3] == pytest.approx(math.log(10 / 4) + 1)  # ln(2.5) + 1 = 1.9163
    assert round(idf[2], 4) == 2.2040 and round(idf[3], 4) == 1.9163


def test_tfidf_values_by_hand(r):
    assert r["norm"] == pytest.approx(7.1458, abs=1e-4)  # sqrt(9 x 2.2040^2 + 2 x 1.9163^2) = sqrt(43.718 + 7.344)
    values = {row["term"]: row["value"] for row in r["rows"]}
    assert values["debt"] == pytest.approx(0.2682, abs=1e-4)  # 1.9163 / 7.1458
    assert values["owe"] == pytest.approx(0.3084, abs=1e-4)  # 2.2040 / 7.1458
    assert sum(v ** 2 for v in values.values()) == pytest.approx(1.0)  # row has length 1


def test_scores_are_the_sum_in_the_table(r):
    for k in range(3):
        by_hand = sum(row["value"] * row["weights"][k] for row in r["rows"]) + r["intercept"][k]
        assert r["scores"][k] == pytest.approx(by_hand)
    assert r["hand_gap"] < 0.002  # the page says the rounded table lands within 0.002


def test_softmax_by_hand(r):
    ex = np.exp(r["scores"])
    assert r["proba"] == pytest.approx(list(ex / ex.sum()))  # predict_proba is just softmax of the scores
    assert sum(r["proba"]) == pytest.approx(1.0)
    assert round(r["proba"][1], 3) == 0.840  # exp(1.574) / (0.506 + 4.825 + 0.410) = 4.825 / 5.740
    assert we.CLASSES[int(np.argmax(r["proba"]))] == "debt_collection"


def test_terms_are_value_times_weight(r):
    k = we.CLASSES.index("debt_collection")
    pieces = {row["term"]: row["value"] * row["weights"][k] for row in r["rows"]}
    for term, contrib in r["terms"]:
        assert contrib == pytest.approx(pieces[term])
    got = [c for _, c in r["terms"]]
    assert got == sorted(got, reverse=True) and r["terms"][0][0] == "debt"
    assert r["terms"][0][1] == pytest.approx(0.2682 * 0.700, abs=1e-3)  # 0.188 on the page


def test_tied_terms_come_out_by_name(r):
    names = [t for t, _ in r["terms"]]
    assert names[1:5] == ["do", "do not", "not owe", "owe"]  # all four are +0.154, same value and same weight
    assert names[5:9] == ["about", "agency", "collection", "collection agency"]  # all four are +0.153, linux used to put collection first


def test_test_set_metrics_by_hand(r):
    m = r["metrics"]
    assert r["preds"][1] == "credit_reporting" and r["preds"][5] == "credit_reporting"  # the two misses the page talks about
    assert m["confusion"] == [[2, 0, 0], [1, 1, 0], [1, 0, 1]]
    for row in m["per_class"]:
        assert row["f1"] == pytest.approx(2 / 3)  # credit p 2/4 r 2/2, the other two p 1/1 r 1/2, all give f1 2/3
    assert m["per_class"][0]["precision"] == pytest.approx(0.5)
    assert m["macro_f1"] == pytest.approx(2 / 3) and m["accuracy"] == pytest.approx(4 / 6)


def test_real_swap_is_the_biggest_one():
    s = we.real_swap(ROOT / we.DEFAULT_RESULTS)
    assert (s["count"], s["total"]) == (35, 120)
    assert (s["biggest"]["true"], s["biggest"]["predicted"]) == ("debt_collection", "credit_reporting")  # so most common is true


def test_page_is_up_to_date():
    assert PAGE.read_text() == we.render(ROOT / we.DEFAULT_RESULTS)  # regenerate with python -m complaint_sorter.worked_example


def test_check_fails_on_a_hand_edit(tmp_path):
    out = tmp_path / "page.md"
    we.main(["--out", str(out), "--results", str(ROOT / we.DEFAULT_RESULTS)])
    we.main(["--out", str(out), "--results", str(ROOT / we.DEFAULT_RESULTS), "--check"])  # fresh file passes
    out.write_text(out.read_text().replace("0.840", "0.850"))
    with pytest.raises(SystemExit):
        we.main(["--out", str(out), "--results", str(ROOT / we.DEFAULT_RESULTS), "--check"])


def test_readme_and_how_it_works_link_the_page():
    assert "docs/WORKED_EXAMPLE.md" in (ROOT / "README.md").read_text()
    assert "WORKED_EXAMPLE.md" in (ROOT / "docs" / "HOW_IT_WORKS.md").read_text()
