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
    assert pyproject_version() == "1.0.0"  # hand check, the design is complete


def section_bullets(text: str, name: str) -> list[str]:
    body = text.split(f"## [{name}]", 1)[1].split("\n## ", 1)[0]  # up to the next version heading
    return [line for line in body.splitlines() if line.startswith("- ")]


def test_section_bullets_on_a_hand_written_changelog():
    text = "## [Unreleased]\n\n## [1.0.0] - 2026-12-20\n\nintro\n\n- a\n- b\n\n## [0.1.0] - 2026-12-19\n\n- c\n"
    assert section_bullets(text, "Unreleased") == []  # empty right after a release
    assert section_bullets(text, "1.0.0") == ["- a", "- b"]  # the intro line is not a bullet
    assert section_bullets(text, "0.1.0") == ["- c"]


def test_unreleased_comes_first_and_holds_nothing_already_released():
    text = CHANGELOG.read_text()
    headings = version_headings(text)
    assert headings[0] == ("Unreleased", None)  # new work goes on top
    assert [n for n, _ in headings].count("Unreleased") == 1
    cite = re.compile(r"\(\[#(\d+)\]\)")
    unreleased = {int(n) for b in section_bullets(text, "Unreleased") for n in cite.findall(b)}
    released_prs = {int(n) for b in section_bullets(text, "1.0.0") for n in cite.findall(b)}
    assert not unreleased & released_prs  # a pull request in 1.0.0 must not also sit under unreleased


def test_release_holds_the_work_since_the_foundation():
    bullets = section_bullets(CHANGELOG.read_text(), "1.0.0")
    cited = {int(n) for b in bullets for n in re.findall(r"\(\[#(\d+)\]\)", b)}
    assert set(range(21, 40)) <= cited  # hand check, pull requests 21 to 39 are the roadmap items after the foundation
    assert bullets[-1].startswith("- Release 1.0.0:")  # the release itself is the last entry


def test_releases_are_semver_dated_and_newest_first():
    rel = released(CHANGELOG.read_text())
    assert [n for n, _ in rel] == ["1.0.0", "0.1.0"]  # hand check of what is released today
    assert rel[0][1] == "2026-12-20"  # the day the release was cut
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


def test_release_notes_exist_for_the_newest_version():
    newest, day = released(CHANGELOG.read_text())[0]
    notes = ROOT / "docs" / "releases" / f"v{newest}.md"
    text = notes.read_text()  # fails if the notes were not written
    assert text.startswith(f"# complaint-sorter {newest}\n")
    assert f"Released {day}." in text  # same date as the changelog heading
    assert f"docs/releases/v{newest}.md" in CHANGELOG.read_text()  # the changelog points at them
