from complaint_sorter import readme_tables, report
from complaint_sorter.markdown import f3, md_escape, pct, shorten, signed, table


def test_numbers_by_hand():
    assert f3(2 / 3) == "0.667"  # 0.6666 rounds up
    assert f3(0.74349) == "0.743"  # 0.74349 rounds down
    assert f3(1) == "1.000"  # whole numbers still get 3 decimals
    assert pct(0.5) == "50.0%"
    assert pct(53 / 100, 0) == "53%"
    assert pct(1 / 3, 2) == "33.33%"
    assert signed(0.008) == "+0.008"  # tf-idf minus bert gap prints with its sign
    assert signed(-0.0121, 4) == "-0.0121"
    assert signed(0.0) == "+0.000"


def test_table_by_hand():
    assert table(["a", "b"], [["1", 2], ["x", "y"]]) == "| a | b |\n|---|---|\n| 1 | 2 |\n| x | y |"  # ints turned into text
    assert table(["only"], []) == "| only |\n|---|"  # header with no rows is still a table


def test_shorten_by_hand():
    assert shorten("a  b\n\nc") == "a b c"  # whitespace collapsed
    assert shorten("one two three", n=13) == "one two three"  # fits, untouched
    assert shorten("one two three", n=9) == "one two ..."  # cut back to the last whole word
    assert shorten("one two, three", n=10) == "one two ..."  # trailing comma dropped before the dots
    assert shorten("abcdefghij", n=4) == "abcd ..."  # one long word has no space to back up to


def test_md_escape():
    assert md_escape("*XXXX* | [x]") == r"\*XXXX\* \| \[x\]"
    assert md_escape("plain text 1.5") == "plain text 1.5"


def test_report_and_readme_use_the_same_helpers():
    assert report.f3 is f3 and report.table is table  # one copy, so findings and readme round the same way
    assert readme_tables.f3 is f3 and readme_tables.table is table
