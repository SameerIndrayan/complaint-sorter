"""the docs have to match the code a student reads"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "complaint_sorter"
HOW = ROOT / "docs" / "HOW_IT_WORKS.md"
README = ROOT / "README.md"
ERRORS = ROOT / "docs" / "results" / "errors.json"

MODULES = sorted(p.name for p in PACKAGE.glob("*.py") if p.name != "__init__.py")  # every real module, init only holds the version
DOCUMENTED = MODULES + ["app/streamlit_app.py"]  # the page lives outside the package but is still code


def headings(text: str) -> list[str]:
    return [line for line in text.splitlines() if re.match(r"#{2,3} ", line)]  # section and subsection lines


def mermaid_block(text: str) -> str:
    blocks = re.findall(r"```mermaid\n(.*?)```", text, flags=re.S)
    assert len(blocks) == 1  # one architecture diagram
    return blocks[0]


def test_module_list_is_not_empty():
    assert "run.py" in MODULES and "transformer.py" in MODULES  # guards against a wrong path making every check pass
    assert len(MODULES) >= 20


@pytest.mark.parametrize("name", DOCUMENTED)
def test_every_module_is_in_how_it_works(name):
    text = HOW.read_text()
    assert f"`{name}`" in text or f"`{name} " in text  # named in backticks somewhere
    assert any(name in h for h in headings(text)), f"{name} has no section heading in HOW_IT_WORKS"  # and has its own section


@pytest.mark.parametrize("name", DOCUMENTED)
def test_every_module_has_a_box_in_the_diagram(name):
    diagram = mermaid_block(README.read_text())
    assert re.search(r"\[\(?" + re.escape(name), diagram), f"{name} has no box in the README diagram"  # box label starts with the file name


def test_diagram_has_no_planned_edges():
    diagram = mermaid_block(README.read_text())
    assert "-.->" not in diagram and "-.-" not in diagram  # dashed means planned, nothing is planned any more
    assert "planned" not in diagram.lower()


def test_diagram_names_no_missing_module():
    diagram = mermaid_block(README.read_text())
    named = set(re.findall(r"((?:app/)?[a-z_]+\.py)", diagram))
    assert named - set(DOCUMENTED) == set()  # a box for a file that does not exist would be wrong too


def _group_rows(text: str) -> dict[str, list[str]]:
    start = text.index("### The error groups")
    rows = {}
    for line in text[start:].splitlines():
        if line.startswith("| ") and not line.startswith("| group") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows[cells[0].replace(" ", "_")] = cells
        elif rows and not line.startswith("|"):
            break  # end of the table
    return rows


def test_error_group_table_matches_errors_json():
    hand = json.loads(ERRORS.read_text())["hand_labels"]
    rows = _group_rows(HOW.read_text())
    assert set(rows) == set(hand["causes"])  # every group in the code is in the table and nothing else
    for cause, cells in rows.items():
        got = hand["causes"][cause]
        lo, hi = got["ci95"]
        assert int(cells[2]) == got["count"]
        assert cells[3] == f"{100 * lo:.1f} to {100 * hi:.1f}"
        assert cells[4] == f"{got['median_confidence']:.2f}"
        assert int(cells[5]) == hand["bert_right_on_sample"][cause]
    assert sum(int(c[2]) for c in rows.values()) == hand["n"] == 100  # the groups split the sample with no overlap


def test_error_group_table_by_hand():
    rows = _group_rows(HOW.read_text())
    label_problems = ["filed_elsewhere", "both_products", "third_product", "shared_issue"]
    assert sum(int(rows[c][2]) for c in label_problems) == 53  # 22 + 21 + 6 + 4, the 53 of 100 in the text
    assert int(rows["model_miss"][5]) == 11
    assert sum(int(r[5]) for c, r in rows.items() if c != "model_miss") == 12  # 6 + 0 + 2 + 0 + 1 + 3, bert right on the other 81
    assert rows["filed_elsewhere"][3] == "15.0 to 31.1"  # wilson for 22 of 100, centre 0.2304 half width 0.0803
