"""download cfpb complaints that have a narrative and cut a small stratified extract

the live cfpb bulk file and search api stopped shipping narrative text, so this
reads a cc0 mirror of the feb 2024 cfpb export (three parquet shards on hugging
face, anonymous download). see docs/DATA.md
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import struct
import zlib
from pathlib import Path

import pandas as pd
import requests

from complaint_sorter.labels import add_labels

MIRROR = "BEE-spoke-data/consumer-finance-complaints"  # cc0 mirror, has-text config
SHARD_URL = "https://huggingface.co/datasets/" + MIRROR + "/resolve/main/has-text/train-{i:05d}-of-00003.parquet"
N_SHARDS = 3
OFFICIAL_ZIP = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
USER_AGENT = "complaint-sorter-fetch/0.1"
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


def download_shards(dest: Path, session: requests.Session | None = None) -> list[Path]:
    """stream the parquet shards to dest, skipping ones already on disk"""
    session = session or requests.Session()
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(N_SHARDS):
        path = dest / f"has-text-{i:05d}.parquet"
        if not path.exists():
            tmp = path.with_suffix(".part")  # never leave a half file under the real name
            with session.get(SHARD_URL.format(i=i), stream=True, timeout=120,
                             headers={"User-Agent": USER_AGENT}) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as fh:
                    for block in resp.iter_content(1 << 20):
                        fh.write(block)
            tmp.rename(path)
        paths.append(path)
    return paths


def clean_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """keep the columns we use, cut long text and drop empty or repeated complaints"""
    df = raw[list(COLUMNS)].rename(columns=COLUMNS)
    df["narrative"] = df["narrative"].fillna("").astype(str).str.strip().str.slice(0, MAX_CHARS)
    df = df[df["narrative"].str.len() > 0].copy()
    df["complaint_id"] = df["complaint_id"].astype("int64")
    df["date_received"] = df["date_received"].astype(str).str.slice(0, 10)  # keep yyyy-mm-dd
    df = df.drop_duplicates("complaint_id").sort_values(["date_received", "complaint_id"])
    return df.reset_index(drop=True)


def load_window(paths: list[Path], start: str, end: str) -> pd.DataFrame:
    """read every shard and keep complaints received in [start, end]"""
    parts = []
    for path in paths:
        part = pd.read_parquet(path, columns=list(COLUMNS))
        d = part["Date received"].astype(str).str.slice(0, 10)
        parts.append(part[(d >= start) & (d <= end)])
    return clean_frame(pd.concat(parts, ignore_index=True))


def stratified_sample(df: pd.DataFrame, cap: int, seed: int, key: str = "product") -> pd.DataFrame:
    """take at most cap complaints per key value per calendar quarter"""
    quarter = pd.PeriodIndex(df["date_received"], freq="Q").astype(str)  # like 2023Q4
    shuffled = df.assign(_q=quarter).sample(frac=1.0, random_state=seed)  # same seed same rows
    keep = shuffled.groupby([key, "_q"]).cumcount() < cap  # first cap rows of each group after the shuffle
    picked = shuffled[keep].drop(columns="_q")
    return picked.sort_values(["date_received", "complaint_id"]).reset_index(drop=True)


def official_header(url: str = OFFICIAL_ZIP, n_bytes: int = 65536) -> list[str]:
    """read only the first bytes of the official zip and return its csv header"""
    resp = requests.get(url, headers={"Range": f"bytes=0-{n_bytes - 1}", "User-Agent": USER_AGENT}, timeout=60)
    resp.raise_for_status()
    return header_from_zip_prefix(resp.content)


def header_from_zip_prefix(raw: bytes) -> list[str]:
    """inflate the start of the first zip member and parse its first csv line"""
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
    ap.add_argument("--cap", type=int, default=60, help="max complaints per product class per quarter")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out", default="data/extract/complaints_sample.csv.gz")
    ap.add_argument("--check-official", action="store_true", help="print the live cfpb csv header and exit")
    args = ap.parse_args(argv)

    if args.check_official:
        header = official_header()
        print(json.dumps({"columns": header, "has_narrative": "Consumer complaint narrative" in header}, indent=2))
        return

    paths = download_shards(Path(args.raw_dir))
    window = add_labels(load_window(paths, args.start, args.end))  # drops products with no class
    sample = stratified_sample(window, args.cap, args.seed, key="product_class").drop(columns="product_class")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False, compression={"method": "gzip", "mtime": 0})  # mtime 0 keeps the file byte stable
    meta = {
        "source": f"https://huggingface.co/datasets/{MIRROR} (has-text config)",
        "retrieved": dt.date.today().isoformat(),
        "start": args.start,
        "end": args.end,
        "cap_per_class_quarter": args.cap,
        "seed": args.seed,
        "max_chars": MAX_CHARS,
        "rows_in_window": int(len(window)),
        "rows_in_extract": int(len(sample)),
    }
    out.with_name(out.name.split(".")[0] + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{len(window)} complaints in window, wrote {len(sample)} to {out}")


if __name__ == "__main__":
    main()
