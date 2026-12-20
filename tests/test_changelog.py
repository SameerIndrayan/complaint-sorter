"""the changelog has to agree with the version the package says it is"""

import re
import tomllib
from datetime import date
from pathlib import Path

import complaint_sorter

ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = ROOT / "CHANGELOG.md"
PYPROJECT = ROOT / "pyproject.toml"

HEADING = re.compile(r"^## \[(?P<name>[^\]]+)\](?: - (?P<day>\d{4}-\d{2}-\d{2}))?$")  # keep a changelog style, date only on releases
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


def version_headings(text: str) -> list[tuple[str, str | None]]:
    found = []
    for line in text.splitlines():
        if line.startswith("## "):  # only second level headings are versions
            m = HEADING.match(line)
            assert m, f"bad version heading: {line!r}"
            found.append((m["name"], m["day"]))
    return found


def released(text: str) -> list[tuple[str, str]]:
    return [(n, d) for n, d in version_headings(text) if n != "Unreleased"]


def pyproject_version() -> str:
    return tomllib.loads(PYPROJECT.read_text())["project"]["version"]


def test_parser_on_a_hand_written_changelog():
    text = "# Changelog\n\n## [Unreleased]\n\n- x\n\n## [0.2.0] - 2026-01-02\n\n- y\n\n## [0.1.0] - 2025-12-31\n"
    assert version_headings(text) == [("Unreleased", None), ("0.2.0", "2026-01-02"), ("0.1.0", "2025-12-31")]
    assert released(text)[0] == ("0.2.0", "2026-01-02")  # newest release is the first one under unreleased


def test_newest_version_matches_pyproject_and_package():
    newest, _ = released(CHANGELOG.read_text())[0]
    assert newest == pyproject_version()  # the issue's done condition, part one
    assert newest == complaint_sorter.__version__  # part two
    assert pyproject_version() == "0.1.0"  # hand check, the foundation is the only release so far


def test_unreleased_comes_first_and_has_entries():
    text = CHANGELOG.read_text()
    headings = version_headings(text)
    assert headings[0] == ("Unreleased", None)  # work since the last release sits on top
    assert [n for n, _ in headings].count("Unreleased") == 1
    section = text.split("## [Unreleased]", 1)[1].split("\n## ", 1)[0]
    assert sum(1 for line in section.splitlines() if line.startswith("- ")) >= 1  # not an empty placeholder


def test_releases_are_semver_dated_and_newest_first():
    rel = released(CHANGELOG.read_text())
    assert [n for n, _ in rel] == ["0.1.0"]  # hand check of what is released today
    for name, day in rel:
        assert SEMVER.match(name), name
        assert day is not None, f"{name} has no date"
        date.fromisoformat(day)  # a real calendar date
    keys = [tuple(int(x) for x in n.split(".")) for n, _ in rel]
    assert keys == sorted(keys, reverse=True)  # newest version at the top
    days = [d for _, d in rel]
    assert days == sorted(days, reverse=True)


def test_every_version_heading_has_a_link():
    text = CHANGELOG.read_text()
    for name, _ in version_headings(text):
        assert re.search(rf"^\[{re.escape(name)}\]: https://", text, flags=re.M), f"{name} has no link line"
