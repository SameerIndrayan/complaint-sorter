"""pull a sample of cfpb complaints that have a narrative, per product and quarter

the live cfpb bulk file and search api stopped shipping narrative text, so this
reads a cc0 mirror of the feb 2024 cfpb export through the hugging face
datasets-server filter api (no key, no sign in). see docs/DATA.md
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import struct
import time
import zlib
from pathlib import Path

import pandas as pd
import requests

from complaint_sorter.labels import RAW_PRODUCTS

MIRROR = "BEE-spoke-data/consumer-finance-complaints"  # cc0 mirror, has-text config
MIRROR_CONFIG = "has-text"
FILTER_URL = "https://datasets-server.huggingface.co/filter"
OFFICIAL_ZIP = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
USER_AGENT = "complaint-sorter-fetch/0.1"
MAX_PAGE = 100  # datasets-server refuses longer pages
MAX_CHARS = 4000  # long narratives are cut so the committed extract stays small

# raw column name -> our column name
COLUMNS = {
    "Complaint ID": "complaint_id",
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "narrative",
    "Company": "company",
    "State": "state",
}


def build_where(product: str, start: str, end: str) -> str:
    """sql-ish where clause for one product and an inclusive date window"""
    if "'" in product:
        raise ValueError("product names with quotes are not expected")
    return (
        f"\"Product\"='{product}' AND \"Date received\">='{start}' "
        f"AND \"Date received\"<='{end}'"
    )


def quarters(start: str, end: str) -> list[tuple[str, str]]:
    """split [start, end] into calendar quarter windows, clipped to the ends"""
    s = dt.date.fromisoformat(start)
    e = dt.date.fromisoformat(end)
    out = []
    cur = s
    while cur <= e:
        q_end_month = ((cur.month - 1) // 3) * 3 + 3  # last month of this quarter
        nxt = dt.date(cur.year + (q_end_month == 12), q_end_month % 12 + 1, 1)  # first day of next quarter
        stop = min(nxt - dt.timedelta(days=1), e)
        out.append((cur.isoformat(), stop.isoformat()))
        cur = nxt
    return out


def chunk_offsets(total: int, cap: int, chunk: int, rng: random.Random) -> list[int]:
    """pick non overlapping chunk starts so we read about cap rows spread over total"""
    if total <= cap:
        return list(range(0, total, chunk))  # small group, read it all
    n_slots = total // chunk  # chunk aligned slots so chunks never overlap
    n_take = -(-cap // chunk)  # ceil division
    return sorted(slot * chunk for slot in rng.sample(range(n_slots), n_take))  # slot index to row offset


class FilterClient:
    """tiny wrapper around the datasets-server filter endpoint with retries"""

    def __init__(self, session: requests.Session | None = None, pause: float = 0.2):
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.pause = pause

    def page(self, where: str, offset: int, length: int) -> tuple[list[dict], int]:
        params = {
            "dataset": MIRROR,
            "config": MIRROR_CONFIG,
            "split": "train",
            "where": where,
            "offset": offset,
            "length": min(length, MAX_PAGE),
        }
        for attempt in range(5):
            resp = self.session.get(FILTER_URL, params=params, timeout=60)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)  # back off and try again
                continue
            resp.raise_for_status()
            body = resp.json()
            time.sleep(self.pause)  # be polite to a free service
            return [r["row"] for r in body.get("rows", [])], int(body.get("num_rows_total", 0))
        raise RuntimeError(f"filter api kept failing for {where!r}")


def sample_group(client: FilterClient, product: str, start: str, end: str,
                 cap: int, rng: random.Random, chunk: int = 10) -> list[dict]:
    """sample up to cap complaints for one product in one window"""
    where = build_where(product, start, end)
    first, total = client.page(where, 0, chunk)
    if total == 0:
        return []
    rows = []
    for off in chunk_offsets(total, cap, chunk, rng):
        got = first if off == 0 else client.page(where, off, chunk)[0]  # first page is already in hand
        rows.extend(got)
    return rows[:cap]


def to_frame(rows: list[dict]) -> pd.DataFrame:
    """keep the columns we use, cut long text and drop empty or repeated complaints"""
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=list(COLUMNS.values()))
    df = df[list(COLUMNS)].rename(columns=COLUMNS)
    df["narrative"] = df["narrative"].fillna("").astype(str).str.strip().str.slice(0, MAX_CHARS)
    df = df[df["narrative"].str.len() > 0]
    df["complaint_id"] = df["complaint_id"].astype("int64")
    df["date_received"] = df["date_received"].astype(str).str.slice(0, 10)  # keep yyyy-mm-dd
    df = df.drop_duplicates("complaint_id").sort_values(["date_received", "complaint_id"])
    return df.reset_index(drop=True)


def fetch_sample(client: FilterClient, start: str, end: str, cap: int, seed: int,
                 products: list[str] | None = None, log=print) -> pd.DataFrame:
    """sample every product in every quarter of the window"""
    rng = random.Random(seed)
    rows: list[dict] = []
    for q_start, q_end in quarters(start, end):
        for product in products or RAW_PRODUCTS:
            got = sample_group(client, product, q_start, q_end, cap, rng)
            if got:
                log(f"{q_start}..{q_end} {product[:50]!r}: {len(got)}")
            rows.extend(got)
    return to_frame(rows)


def official_header(url: str = OFFICIAL_ZIP, n_bytes: int = 65536) -> list[str]:
    """read only the first bytes of the official zip and return its csv header"""
    resp = requests.get(url, headers={"Range": f"bytes=0-{n_bytes - 1}", "User-Agent": USER_AGENT}, timeout=60)
    resp.raise_for_status()
    raw = resp.content
    if raw[:4] != b"PK\x03\x04":
        raise ValueError("not a zip local file header")
    name_len, extra_len = struct.unpack("<HH", raw[26:30])  # zip local header layout
    text = zlib.decompressobj(-15).decompress(raw[30 + name_len + extra_len:])  # raw deflate stream
    first_line = text.split(b"\n", 1)[0].decode("utf-8-sig")
    return next(csv.reader([first_line]))  # header has quoted names with commas


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2024-02-09")
    ap.add_argument("--cap", type=int, default=30, help="max complaints per product per quarter")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/extract/complaints_sample.csv.gz")
    ap.add_argument("--check-official", action="store_true", help="print the live cfpb csv header and exit")
    args = ap.parse_args(argv)

    if args.check_official:
        header = official_header()
        print(json.dumps({"columns": header, "has_narrative": "Consumer complaint narrative" in header}, indent=2))
        return

    df = fetch_sample(FilterClient(), args.start, args.end, args.cap, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, compression="gzip")
    meta = {
        "source": f"https://huggingface.co/datasets/{MIRROR} ({MIRROR_CONFIG})",
        "api": FILTER_URL,
        "retrieved": dt.date.today().isoformat(),
        "start": args.start,
        "end": args.end,
        "cap_per_product_quarter": args.cap,
        "seed": args.seed,
        "max_chars": MAX_CHARS,
        "rows": int(len(df)),
    }
    out.with_suffix("").with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(df)} rows to {out}")


if __name__ == "__main__":
    main()
