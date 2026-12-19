import random

import pandas as pd
import pytest

from complaint_sorter import fetch


def test_build_where_quotes_product_and_dates():
    where = fetch.build_where("Debt collection", "2023-01-01", "2023-03-31")
    assert where == (
        "\"Product\"='Debt collection' AND \"Date received\">='2023-01-01' "
        "AND \"Date received\"<='2023-03-31'"
    )


def test_build_where_rejects_quote_in_product():
    with pytest.raises(ValueError):
        fetch.build_where("Bob's loans", "2023-01-01", "2023-03-31")


def test_quarters_are_clipped_and_cover_window():
    got = fetch.quarters("2023-11-15", "2024-02-09")
    assert got == [("2023-11-15", "2023-12-31"), ("2024-01-01", "2024-02-09")]


def test_quarters_full_year():
    got = fetch.quarters("2022-01-01", "2022-12-31")
    assert [q[0] for q in got] == ["2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01"]
    assert [q[1] for q in got] == ["2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31"]


def test_chunk_offsets_small_group_reads_everything():
    assert fetch.chunk_offsets(25, 30, 10, random.Random(0)) == [0, 10, 20]


def test_chunk_offsets_large_group_is_aligned_and_distinct():
    offs = fetch.chunk_offsets(1000, 30, 10, random.Random(1))
    assert len(offs) == 3
    assert len(set(offs)) == 3
    assert all(o % 10 == 0 and 0 <= o <= 990 for o in offs)


class FakeResp:
    def __init__(self, status, body):
        self.status_code = status
        self._body = body

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    """serves a fixed table and records each request"""

    def __init__(self, table, fail_first=0):
        self.table = table
        self.headers = {}
        self.calls = []
        self.fail_first = fail_first

    def get(self, url, params, timeout):
        self.calls.append(params)
        if self.fail_first:
            self.fail_first -= 1
            return FakeResp(503, {})
        off, n = params["offset"], params["length"]
        rows = [{"row": r} for r in self.table[off:off + n]]
        return FakeResp(200, {"rows": rows, "num_rows_total": len(self.table)})


def make_row(i, text="my card was charged twice"):
    return {
        "Complaint ID": 1000 + i,
        "Date received": "2023-02-0%d" % (1 + i % 9),
        "Product": "Credit card",
        "Sub-product": "Store credit card",
        "Issue": "Problem with a purchase shown on your statement",
        "Sub-issue": None,
        "Consumer complaint narrative": text,
        "Company": "Bank",
        "State": "CA",
        "ZIP code": "94110",
    }


def test_sample_group_caps_rows(monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    sess = FakeSession([make_row(i) for i in range(500)])
    rows = fetch.sample_group(fetch.FilterClient(sess), "Credit card", "2023-01-01", "2023-03-31", 30, random.Random(3))
    assert len(rows) == 30
    assert len({r["Complaint ID"] for r in rows}) == 30
    assert sess.headers["User-Agent"] == fetch.USER_AGENT


def test_client_retries_on_503(monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    sess = FakeSession([make_row(0)], fail_first=2)
    rows, total = fetch.FilterClient(sess).page("x", 0, 10)
    assert total == 1 and len(rows) == 1
    assert len(sess.calls) == 3


def test_to_frame_renames_cuts_and_dedupes():
    long_text = "a" * (fetch.MAX_CHARS + 50)
    rows = [make_row(0, long_text), make_row(0, long_text), make_row(1, "   "), make_row(2, None)]
    df = fetch.to_frame(rows)
    assert list(df.columns) == list(fetch.COLUMNS.values())
    assert df["complaint_id"].tolist() == [1000]
    assert len(df.loc[0, "narrative"]) == fetch.MAX_CHARS


def test_to_frame_empty():
    assert fetch.to_frame([]).empty
