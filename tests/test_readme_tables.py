import json
import re
import shutil
from pathlib import Path

import pytest

from complaint_sorter.readme_tables import BLOCKS, MARKER, fill, main

FIXTURE = Path(__file__).parent / "fixtures" / "readme"  # two classes, 10 test complaints, every number worked out by hand
RESULTS = FIXTURE / "results"
ROOT = Path(__file__).parent.parent


@pytest.fixture
def text():
    return fill((FIXTURE / "README.md").read_text(), RESULTS)


def block(text, name):
    return re.search(rf"<!-- results:{name} -->\n(.*?)<!-- /results:{name} -->", text, re.S).group(1)


def test_text_outside_markers_is_kept(text):
    before = MARKER.split((FIXTURE / "README.md").read_text())
    after = MARKER.split(text)
    assert before[0::3] == after[0::3]  # split gives text, name, body, text, ... so every third piece is outside a block
    assert "0.123 typed here is not touched" in text
    assert "| stale | table |" not in text and "| old |" not in text  # the stale tables are gone


def test_fill_is_idempotent(text):
    assert fill(text, RESULTS) == text


def test_tuning_best_per_group(text):
    t = block(text, "tuning")
    assert "| logistic regression | word | 0.25, 0.5 | 0.25 | 0.720 |" in t  # alphas sorted, 0.72 beats 0.70
    assert "| linear SVM, calibrated | word+char | 1, 2 | 1 | **0.750** |" in t  # exact tie keeps the smaller alpha, overall best in bold
    assert "word+char | 0.0625" not in t  # no row for a group the grid did not try


def test_per_class_by_hand(text):
    t = block(text, "tfidf_per_class")
    # cm [[3,1],[2,4]]: checking precision 3/5 recall 3/4 f1 2/3, money precision 4/5 recall 4/6 f1 8/11
    assert "| checking_savings | 0.600 | 0.750 | 0.667 | 4 |" in t
    assert "| money_transfer | 0.800 | 0.667 | 0.727 | 6 |" in t


def test_swaps_read_from_both_matrices(text):
    t = block(text, "swaps")
    assert "| money transfer called checking or savings | 2 of 6 (33.3%) | 3 of 6 (50.0%) |" in t
    assert "| checking or savings called money transfer | 1 of 4 (25.0%) | 0 of 4 (0.0%) |" in t  # not in the bert top swaps, read off its matrix
    assert t.index("money transfer called") < t.index("checking or savings called")  # tf-idf order


def test_bert_vs_tfidf_bold_only_when_different(text):
    t = block(text, "bert_vs_tfidf")
    assert "| macro F1 | 0.697 | 0.697 |" in t  # both 23/33, a tie gets no bold
    assert "| weighted F1 | **0.700** | 0.680 |" in t
    assert "| training time | **10.0 s** | 300.0 s |" in t  # lower is better for time
    assert "| scoring the 10 test complaints |  | 1.2 s |" in t  # 1.25 rounds half to even


def test_bootstrap_four_decimals(text):
    t = block(text, "bootstrap")
    assert "| test window macro F1 | point | 95 percent interval | bootstrap sd |" in t
    assert "| TF-IDF minus BERT | +0.0500 | -0.0100 to +0.1100 | 0.0300 |" in t


def test_cost_rows(text):
    t = block(text, "cost")
    assert "| latency, one complaint at a time, p50 / p95 | **1.50 ms / 3.00 ms** | 6.00 ms / 9.00 ms |" in t
    assert "| batch throughput | **1,000 complaints/s** | 250 complaints/s |" in t  # higher is better here
    assert "| time to score the test window in batch | **0.01 s** | 0.04 s |" in t  # 10 / 1000 and 10 / 250


def test_split_gap_mean_and_order(text):
    t = block(text, "split_gap_per_class")
    assert "random split, mean of 2 seeds" in t
    assert "| checking_savings | 0.600 | 0.750 | +0.150 |" in t  # (0.7 + 0.8) / 2 - 0.6
    assert "| money_transfer | 0.700 | 0.650 | -0.050 |" in t
    assert t.index("checking_savings") < t.index("money_transfer")  # biggest gap first


def test_unknown_marker_fails():
    with pytest.raises(ValueError, match="no table writer"):
        fill("<!-- results:nope -->\n<!-- /results:nope -->\n", RESULTS)


def test_missing_end_marker_fails():
    with pytest.raises(ValueError, match="no matching end"):
        fill("<!-- results:tuning -->\n| a |\n", RESULTS)


def test_marker_twice_fails():
    one = "<!-- results:tuning -->\n<!-- /results:tuning -->\n"
    with pytest.raises(ValueError, match="twice"):
        fill(one + one, RESULTS)


def test_missing_results_file_stops(tmp_path):
    with pytest.raises(SystemExit):
        fill("<!-- results:tuning -->\n<!-- /results:tuning -->\n", tmp_path)


def test_main_writes_then_check(tmp_path, capsys):
    readme = tmp_path / "README.md"
    shutil.copy(FIXTURE / "README.md", readme)
    args = ["--readme", str(readme), "--results-dir", str(RESULTS)]
    with pytest.raises(SystemExit):
        main(args + ["--check"])  # the fixture starts stale
    main(args)
    main(args + ["--check"])
    assert "7 tables match" in capsys.readouterr().out


def test_check_catches_a_changed_result(tmp_path):
    results = tmp_path / "results"
    shutil.copytree(RESULTS, results)
    readme = tmp_path / "README.md"
    readme.write_text(fill((FIXTURE / "README.md").read_text(), results))
    boot = json.loads((results / "bootstrap.json").read_text())
    boot["bootstrap"]["diff"]["point"] = 0.06  # a rerun moved the gap
    (results / "bootstrap.json").write_text(json.dumps(boot))
    with pytest.raises(SystemExit):
        main(["--readme", str(readme), "--results-dir", str(results), "--check"])


def test_hand_edit_inside_a_block_is_caught(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(fill((FIXTURE / "README.md").read_text(), RESULTS).replace("| **0.750** |", "| **0.760** |"))
    with pytest.raises(SystemExit):
        main(["--readme", str(readme), "--results-dir", str(RESULTS), "--check"])


def test_real_readme_has_every_block_and_matches_results():
    text = (ROOT / "README.md").read_text()
    names = [m.group(1) for m in MARKER.finditer(text)]
    assert sorted(names) == sorted(BLOCKS)  # every writer is used once and nothing else
    assert fill(text, ROOT / "docs" / "results") == text, "README tables are stale, run python -m complaint_sorter.readme_tables"


def test_ci_badge_points_at_the_ci_workflow():
    first = (ROOT / "README.md").read_text().split("\n## ")[0]  # badge sits above the first section
    badge = "[![ci](https://github.com/SameerIndrayan/complaint-sorter/actions/workflows/ci.yml/badge.svg)]"
    assert badge + "(https://github.com/SameerIndrayan/complaint-sorter/actions/workflows/ci.yml)" in first
    assert (ROOT / ".github" / "workflows" / "ci.yml").exists()
