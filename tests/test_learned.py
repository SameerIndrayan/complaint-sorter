"""what i learned and next steps in the readme may only use numbers that are in docs/results"""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RESULTS = ROOT / "docs" / "results"

DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")  # full dates like 2024-02-09
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")  # a bare year like 2023
NUMBER = re.compile(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?(?![\w])")  # 0.751, +0.041, 1,190, 378 but not f1 or top-3
SKIP = re.compile(r"\b(?:F1|top-\d|top \d)\b")  # names that hold a digit but are not results


def section(text: str, heading: str) -> str:
    start = text.index(f"## {heading}\n")  # fails loudly if the section is missing
    end = text.find("\n## ", start + 1)
    return text[start:end]


def leaves(obj, numbers: list, strings: list):
    if isinstance(obj, dict):
        for v in obj.values():
            leaves(v, numbers, strings)
    elif isinstance(obj, list):
        for v in obj:
            leaves(v, numbers, strings)
    elif isinstance(obj, bool):
        return  # true and false are not numbers here
    elif isinstance(obj, (int, float)):
        numbers.append(obj)
    elif isinstance(obj, str):
        strings.append(obj)


def load_results(folder: Path) -> tuple[list, list]:
    numbers, strings = [], []
    for path in sorted(folder.rglob("*.json")):  # full/ too
        leaves(json.loads(path.read_text()), numbers, strings)
    return numbers, strings


def tokens(text: str) -> tuple[list[str], list[str], list[str]]:
    text = re.sub(r"`[^`]*`", " ", text)  # commands and flags in backticks are not results
    dates = DATE.findall(text)
    text = DATE.sub(" ", text)
    years = YEAR.findall(text)
    text = YEAR.sub(" ", text)
    text = SKIP.sub(" ", text)
    return dates, years, NUMBER.findall(text)


def number_found(token: str, numbers: list) -> bool:
    plain = token.replace(",", "").lstrip("+")  # 1,190 is 1190, +0.041 is 0.041
    decimals = len(plain.split(".")[1]) if "." in plain else 0
    for v in numbers:
        if f"{v:.{decimals}f}" == plain:  # same rounding the report uses
            return True
        if f"{100 * v:.{decimals}f}" == plain:  # a share written as percent
            return True
        if v < 0 and f"{-v:.{decimals}f}" == plain:
            return True  # underconfident by 0.083 is a gap of -0.083 in the file
    return False


def missing(text: str, numbers: list, strings: list) -> list[str]:
    dates, years, nums = tokens(text)
    gone = [d for d in dates if not any(d in s for s in strings)]  # a date must be in some result string
    gone += [y for y in years if not any(y in s for s in strings)]
    gone += [n for n in nums if not number_found(n, numbers)]
    return gone


# hand checked cases on a tiny made up results set, so the checker itself is trusted

TINY_NUMBERS = [0.7514575691256983, 0.04142938465208612, 1190, 0.40336134453781514, -0.0830, 378.3107145410031]
TINY_STRINGS = ["2024-02-09", "2023-10-01"]


def test_tokens_split_dates_years_and_numbers():
    dates, years, nums = tokens("on 2024-02-09 after the 2023 rename, F1 0.751 top-3 0.920 and `--max 300000`")
    assert dates == ["2024-02-09"]
    assert years == ["2023"]
    assert nums == ["0.751", "0.920"]  # f1, top-3 and the backticked flag are skipped


def test_rounding_and_percent_by_hand():
    assert number_found("0.751", TINY_NUMBERS)  # 0.75145 rounds to 0.751
    assert number_found("+0.041", TINY_NUMBERS)  # sign is dropped before the compare
    assert number_found("1,190", TINY_NUMBERS)  # thousands comma
    assert number_found("40.3", TINY_NUMBERS)  # 0.4034 as a percent
    assert number_found("378", TINY_NUMBERS)  # seconds rounded to whole
    assert number_found("0.083", TINY_NUMBERS)  # size of a negative gap
    assert not number_found("0.752", TINY_NUMBERS)  # one off in the last digit fails
    assert number_found("0.75", TINY_NUMBERS)  # fewer decimals is still a fair rounding


def test_made_up_numbers_are_caught():
    text = "macro F1 0.751 on 1,190 complaints, then 0.999 and 42 people, data until 2025-01-01"
    assert missing(text, TINY_NUMBERS, TINY_STRINGS) == ["2025-01-01", "0.999", "42"]


@pytest.mark.parametrize("heading", ["What I learned", "Next steps"])
def test_every_number_is_in_results(heading):
    numbers, strings = load_results(RESULTS)
    assert len(numbers) > 1000  # guards against a wrong path making the check trivial
    text = section(README.read_text(), heading)
    assert tokens(text)[2], f"{heading} has no numbers, the check would be empty"
    assert missing(text, numbers, strings) == []


def test_sections_sit_before_limitations():
    text = README.read_text()
    assert text.index("## What I learned") < text.index("## Next steps") < text.index("## Limitations")


def test_release_notes_results_are_in_results():
    numbers, strings = load_results(RESULTS)
    text = section((ROOT / "docs" / "releases" / "v1.0.0.md").read_text(), "Results at release")
    assert len(tokens(text)[2]) > 20  # the section is mostly numbers, so the check is not empty
    assert missing(text, numbers, strings) == []
