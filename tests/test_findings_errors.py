import json
from pathlib import Path

from complaint_sorter.findings_errors import load_quotes, section_errors
from complaint_sorter.report import render

FIXTURE = Path(__file__).parent / "fixtures" / "report"  # same 12 complaint fixture test_report.py uses
NARRATIVES = FIXTURE / "narratives.csv"


def errors_json() -> dict:
    return json.loads((FIXTURE / "errors.json").read_text())


def test_section_is_what_render_puts_in_the_report():
    sample, narratives = load_quotes(FIXTURE, NARRATIVES)
    assert section_errors(errors_json(), sample, narratives) in render(FIXTURE, NARRATIVES)  # the split out code is the code render runs


def test_no_hand_labels_stops_after_rule_tags():
    er = errors_json()
    del er["hand_labels"]
    sample, narratives = load_quotes(FIXTURE, NARRATIVES)
    text = section_errors(er, sample, narratives)
    assert "### Rule tags on every test error" in text
    assert "### Hand labelled causes" not in text and "### Quoted complaints" not in text  # quotes need hand labels too
    assert text.splitlines()[-1] == ("1 complaints are wrong for both models, 1 of them with the same wrong class. "
                                     "2 are wrong only for the TF-IDF SVM and 2 only for the small BERT.")  # overlap sentence is the last line


def test_no_sample_keeps_hand_labels_drops_quotes():
    text = section_errors(errors_json(), [], {})
    assert "### Hand labelled causes" in text
    assert "### Quoted complaints" not in text
    assert text.endswith("| b -> a | 1 | model_miss 1 |")  # ends on the last swap row, no trailing blank line


def test_rule_tag_counts_by_hand():
    text = section_errors(errors_json(), [], {})
    assert "| errors in total | 3 | 3 |" in text  # overlap says 1 both wrong + 2 only tfidf = 3, and 1 + 2 only bert = 3


def test_load_quotes_without_a_sample_file(tmp_path):
    assert load_quotes(tmp_path, NARRATIVES) == ([], {})  # no csv yet, nothing to quote and the extract is never opened


def test_load_quotes_reads_only_the_quoted_narratives():
    sample, narratives = load_quotes(FIXTURE, NARRATIVES)
    assert len(sample) == len((FIXTURE / "error_sample.csv").read_text().strip().splitlines()) - 1  # every labelled row, header off
    causes = {r["cause"] for r in sample}
    assert len(narratives) == len(causes)  # one narrative per cause, the first row of each
    assert set(narratives) <= {int(r["complaint_id"]) for r in sample}  # never a complaint outside the sample
