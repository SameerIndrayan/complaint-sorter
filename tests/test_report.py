import json
import shutil
from pathlib import Path

import pytest

from complaint_sorter.report import HEADER, main, md_escape, pick_quotes, read_sample, render, shorten

FIXTURE = Path(__file__).parent / "fixtures" / "report"  # 3 classes, 12 test complaints, numbers worked out by hand
NARRATIVES = FIXTURE / "narratives.csv"
ROOT = Path(__file__).parent.parent


@pytest.fixture
def text():
    return render(FIXTURE, NARRATIVES)


def test_shorten_by_hand():
    assert shorten("a  b\n\nc") == "a b c"  # whitespace collapsed
    assert shorten("one two three", n=13) == "one two three"  # fits, untouched
    assert shorten("one two three", n=9) == "one two ..."  # cut back to the last whole word
    assert shorten("one two, three", n=10) == "one two ..."  # trailing comma dropped before the dots
    assert shorten("abcdefghij", n=4) == "abcd ..."  # one long word has no space to back up to


def test_md_escape():
    assert md_escape("*XXXX* | [x]") == r"\*XXXX\* \| \[x\]"
    assert md_escape("plain text 1.5") == "plain text 1.5"


def test_pick_quotes_first_of_each_cause_in_cause_order():
    rows = [{"complaint_id": "1", "cause": "vague"}, {"complaint_id": "2", "cause": "filed_elsewhere"},
            {"complaint_id": "3", "cause": "vague"}]
    picked = pick_quotes(rows)
    assert [r["complaint_id"] for r in picked] == ["2", "1"]  # filed_elsewhere comes before vague in CAUSES, 3 is a second vague


def test_render_header_and_model_tables(text):
    assert text.startswith(HEADER + "\n\n# Findings")
    assert "\n\n\n" not in text
    assert "scored on the newest 12 (2023-10-01 to 2024-02-07)" in text
    # tfidf cm [[3,1,1],[1,3,0],[0,0,3]]: a precision 3/4 recall 3/5 f1 2/3, bert a 4/5 4/5 4/5
    assert "| a | 0.750 | 0.600 | 0.667 | 0.800 | 0.800 | 0.800 | 5 |" in text
    assert "| b | 0.750 | 0.750 | 0.750 | 0.667 | 0.500 | 0.571 | 4 |" in text  # bert b f1 2*(2/3)(1/2)/(7/6) = 4/7
    assert "| macro F1 | 0.758 | 0.743 |" in text  # (2/3+3/4+6/7)/3 and (4/5+4/7+6/7)/3
    # c ties at 6/7, so bert is higher on a only, gain 0.8-2/3, loss 4/7-3/4
    assert "higher F1 on 1 of 3 classes. Its biggest gain is a (+0.133) and its biggest loss is b (-0.179)." in text


def test_render_confusion(text):
    assert "| **a** | **3** | 1 | 1 | 5 |" in text  # diagonal bold, row total 5
    assert "| **b** | 1 | **2** | 1 | 4 |" in text  # bert row b
    assert "| 1 | a -> b: 1 of 5 | a -> b: 1 of 5 |" in text
    assert "| 3 | b -> a: 1 of 4 | b -> c: 1 of 4 |" in text  # ties keep matrix order
    assert "The biggest confusion is a predicted as b, 1 of 5 test complaints." in text
    assert "![" not in text  # no figure folder given, no broken image links


def test_render_bootstrap_verdict(text, tmp_path):
    assert "| TF-IDF SVM minus small BERT | +0.015 | -0.050 to +0.080 |" in text  # 0.7579 - 0.7429
    assert "so the two models are tied at this test size" in text
    results = tmp_path / "results"
    shutil.copytree(FIXTURE, results)
    boot = json.loads((results / "bootstrap.json").read_text())
    boot["bootstrap"]["diff"]["low"] = 0.01  # interval above 0 now
    (results / "bootstrap.json").write_text(json.dumps(boot))
    assert "so the TF-IDF SVM is better beyond resampling noise" in render(results, NARRATIVES)


def test_render_calibration_cost_split_ablation(text):
    assert "| TF-IDF SVM | 0.150 | 0.600 | 0.750 | -0.150 (underconfident) | 0.400 | 0.900 |" in text
    assert "| 0.9 to 1.0 | 0 |  |  | 8 | 0.950 | 0.875 |" in text  # empty bin left blank
    assert "| small BERT | 300.0 s | 6.00 ms / 9.00 ms | 1,000 |" in text
    assert "The small BERT took 30 times as long to train." in text  # 300 / 10
    assert "| test macro F1 | 0.750 | 0.800 | 0.780 to 0.820 | +0.050 |" in text
    assert "Every random split scores above the time split" in text
    assert "0.111 lower on the renamed products" in text  # 7/9 - 2/3
    assert "| keep | 0.810 | 0.760 | 0.750 | 0.900 |" in text
    assert "The modes are within 0.0100 test macro F1 of each other." in text  # 0.76 - 0.75


def test_render_errors_and_quotes(text):
    assert "| heavy_redaction (at least 1 token in 10 is a XXXX placeholder) | 4 | 50.0% | 12.5% |" in text
    assert "| filed_elsewhere |" in text and "| 1 | 6% to 79% | 0.800 | 0 |" in text  # wilson 1 of 3 is 0.061 to 0.792
    assert "| a -> c | 1 | vague 1 |" in text
    assert "1 are label problems" in text  # only filed_elsewhere of the four label causes
    assert "> I was charged twice by \\*XXXX\\* for the same order and nobody will refund it." in text  # newline and spaces collapsed, stars escaped
    assert "> Help" in text
    long = [line for line in text.splitlines() if line.startswith("> word")][0]
    assert long.endswith(" ...") and len(long) <= 2 + 320 + 4
    assert "Note: clearly b." in text  # no double full stop
    assert "not sampled" not in text  # only sampled ids are quoted


def test_main_writes_and_check(tmp_path, capsys):
    out = tmp_path / "docs" / "FINDINGS.md"
    args = ["--results-dir", str(FIXTURE), "--data", str(NARRATIVES), "--fig-dir", str(tmp_path / "nofigs"), "--out", str(out)]
    main(args)
    assert out.read_text() == render(FIXTURE, NARRATIVES)
    main(args + ["--check"])
    assert "up to date" in capsys.readouterr().out
    out.write_text(out.read_text() + "hand edit\n")
    with pytest.raises(SystemExit):
        main(args + ["--check"])  # a hand edit is caught


def test_main_links_figures_relative_to_report(tmp_path):
    figs = tmp_path / "docs" / "figures"
    figs.mkdir(parents=True)
    out = tmp_path / "docs" / "FINDINGS.md"
    main(["--results-dir", str(FIXTURE), "--data", str(NARRATIVES), "--fig-dir", str(figs), "--out", str(out)])
    assert "](figures/confusion_tfidf.png)" in out.read_text()
    assert "](figures/reliability_both.png)" in out.read_text()


def test_missing_results_file_stops(tmp_path):
    with pytest.raises(SystemExit):
        render(tmp_path, NARRATIVES)


def test_missing_narrative_stops(tmp_path):
    (tmp_path / "n.csv").write_text("complaint_id,narrative\n101,only one\n")
    with pytest.raises(SystemExit):
        render(FIXTURE, tmp_path / "n.csv")  # 102 and 103 are sampled but missing


def test_unfinished_labels_give_no_quotes(tmp_path):
    results = tmp_path / "results"
    shutil.copytree(FIXTURE, results)
    rows = read_sample(results / "error_sample.csv")
    lines = (results / "error_sample.csv").read_text().splitlines()
    lines[1] = lines[1].replace(",filed_elsewhere,", ",,")  # one row not labelled yet
    (results / "error_sample.csv").write_text("\n".join(lines) + "\n")
    assert len(rows) == 3
    assert "### Quoted complaints" not in render(results, NARRATIVES)


def test_committed_findings_is_generated():
    committed = ROOT / "docs" / "FINDINGS.md"
    fresh = render(ROOT / "docs" / "results", ROOT / "data" / "extract" / "complaints_sample.csv.gz", "figures")
    assert committed.read_text() == fresh, "docs/FINDINGS.md was edited by hand or is stale, run python -m complaint_sorter.report"
