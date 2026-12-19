import io
import zipfile

import pandas as pd

from complaint_sorter import fetch


def raw_row(i, date="2023-02-01", product="Credit card", text="my card was charged twice"):
    return {
        "Complaint ID": 1000 + i,
        "Date received": date,
        "Product": product,
        "Sub-product": "Store credit card",
        "Issue": "Problem with a purchase shown on your statement",
        "Sub-issue": None,
        "Consumer complaint narrative": text,
        "Company": "Bank",
        "State": "CA",
        "ZIP code": "94110",  # extra column that should be dropped
    }


def test_clean_frame_renames_cuts_and_dedupes():
    long_text = "a" * (fetch.MAX_CHARS + 50)
    raw = pd.DataFrame([raw_row(0, text=long_text), raw_row(0, text=long_text),
                        raw_row(1, text="   "), raw_row(2, text=None)])
    df = fetch.clean_frame(raw)
    assert list(df.columns) == list(fetch.COLUMNS.values())
    assert df["complaint_id"].tolist() == [1000]
    assert len(df.loc[0, "narrative"]) == fetch.MAX_CHARS


def test_load_window_keeps_inclusive_dates(tmp_path):
    raw = pd.DataFrame([raw_row(0, "2022-12-31"), raw_row(1, "2023-01-01"),
                        raw_row(2, "2023-03-31"), raw_row(3, "2023-04-01")])
    path = tmp_path / "shard.parquet"
    raw.to_parquet(path)
    df = fetch.load_window([path], "2023-01-01", "2023-03-31")
    assert df["complaint_id"].tolist() == [1001, 1002]


def test_stratified_sample_caps_each_product_quarter():
    rows = [raw_row(i, "2023-01-15") for i in range(10)]  # 10 credit card in q1
    rows += [raw_row(100 + i, "2023-04-15") for i in range(3)]  # 3 credit card in q2
    rows += [raw_row(200 + i, "2023-01-20", product="Mortgage") for i in range(7)]  # 7 mortgage in q1
    df = fetch.clean_frame(pd.DataFrame(rows))
    out = fetch.stratified_sample(df, cap=4, seed=0)
    counts = out.groupby(["product", out["date_received"].str[:7]]).size().to_dict()
    assert counts == {("Credit card", "2023-01"): 4, ("Credit card", "2023-04"): 3, ("Mortgage", "2023-01"): 4}


def test_stratified_sample_is_repeatable():
    df = fetch.clean_frame(pd.DataFrame([raw_row(i, "2023-01-15") for i in range(50)]))
    a = fetch.stratified_sample(df, cap=5, seed=7)["complaint_id"].tolist()
    b = fetch.stratified_sample(df, cap=5, seed=7)["complaint_id"].tolist()
    assert a == b


def test_header_from_zip_prefix_reads_quoted_header():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("complaints.csv", 'Date received,Product,"Timely response?",Complaint ID\n2024-01-01,Mortgage,Yes,1\n')
    prefix = buf.getvalue()[:200]  # only the start, like a range request
    assert fetch.header_from_zip_prefix(prefix) == ["Date received", "Product", "Timely response?", "Complaint ID"]


class FakeResp:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, n):
        yield self.data


class FakeSession:
    def __init__(self):
        self.urls = []

    def get(self, url, **kw):
        self.urls.append(url)
        return FakeResp(b"PAR1")


def test_download_shards_skips_existing(tmp_path):
    (tmp_path / "has-text-00001.parquet").write_bytes(b"old")
    sess = FakeSession()
    paths = fetch.download_shards(tmp_path, sess)
    assert [p.name for p in paths] == ["has-text-00000.parquet", "has-text-00001.parquet", "has-text-00002.parquet"]
    assert len(sess.urls) == 2  # shard 1 was already there
    assert sess.urls[0].endswith("has-text/train-00000-of-00003.parquet")
    assert (tmp_path / "has-text-00001.parquet").read_bytes() == b"old"
    assert not list(tmp_path.glob("*.part"))
