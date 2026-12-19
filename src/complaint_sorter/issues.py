"""check the issue table on real data: coverage, drops, and how much the issue names drift into the test window"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from complaint_sorter.labels import ISSUE_CLASSES, ISSUE_MAP, add_issue_labels, add_labels
from complaint_sorter.run import DEFAULT_DATA, load_extract
from complaint_sorter.split import time_split

DEFAULT_OUT = "docs/results/issue_labels.json"
RAW_COLUMNS = {"Date received": "date_received", "Product": "product", "Sub-product": "sub_product", "Issue": "issue"}


def coverage(df: pd.DataFrame) -> dict:
    """rows kept and dropped per product class, plus raw issue names vs stable issues"""
    out = {}
    for cls, part in df.groupby("product_class"):
        kept = part["issue_class"].notna()
        out[cls] = {
            "rows": int(len(part)),
            "rows_dropped": int((~kept).sum()),
            "raw_issue_names": int(part["issue"].nunique()),
            "stable_issues": int(part.loc[kept, "issue_class"].nunique()),
        }
    total = int(len(df))
    dropped = int(df["issue_class"].isna().sum())
    return {"rows": total, "rows_dropped": dropped, "drop_share": dropped / total if total else 0.0, "per_class": out}


def unseen_share(train: pd.DataFrame, test: pd.DataFrame, col: str) -> dict:
    """share of test rows whose (product class, col) pair never shows up in train, dropped rows left out"""
    seen = set(zip(train["product_class"], train[col]))
    rows = test[test["issue_class"].notna()]  # dropped issues are not routing targets
    new = [(c, v) not in seen for c, v in zip(rows["product_class"], rows[col])]
    n_new = int(sum(new))
    return {"rows": int(len(rows)), "unseen_rows": n_new, "unseen_share": n_new / len(rows) if len(rows) else 0.0,
            "unseen_pairs": sorted({f"{c} | {v}" for (c, v), is_new in zip(zip(rows["product_class"], rows[col]), new) if is_new})}


def drift(df: pd.DataFrame) -> dict:
    """raw issue names vs stable issues the train window never saw, in the val and test windows"""
    parts = time_split(df)
    return {
        name: {"raw_issue": unseen_share(parts["train"], parts[name], "issue"),
               "stable_issue": unseen_share(parts["train"], parts[name], "issue_class")}
        for name in ("val", "test")
    }


def load_raw(raw_dir: str | Path) -> pd.DataFrame:
    """every complaint in the downloaded parquet shards, only the label columns"""
    paths = sorted(Path(raw_dir).glob("has-text-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet shards in {raw_dir}, run python -m complaint_sorter.fetch first")
    raw = pd.concat([pd.read_parquet(p, columns=list(RAW_COLUMNS)) for p in paths], ignore_index=True)
    raw = raw.rename(columns=RAW_COLUMNS)
    raw["date_received"] = raw["date_received"].astype(str).str.slice(0, 10)
    return raw


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--raw-dir", default=None, help="also check every complaint in the downloaded shards")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    df = add_issue_labels(load_extract(args.data))
    result = {
        "data": args.data,
        "table": {"product_classes": len(ISSUE_MAP), "raw_pairs": sum(len(m) for m in ISSUE_MAP.values()),
                  "dropped_pairs": sum(v is None for m in ISSUE_MAP.values() for v in m.values()),
                  "stable_issues": {c: len(v) for c, v in ISSUE_CLASSES.items()}},
        "extract": coverage(df),
        "drift": drift(df),
    }
    if args.raw_dir:
        raw = add_issue_labels(add_labels(load_raw(args.raw_dir)))  # raises on any name missing from either table
        result["full_export"] = {"first": raw["date_received"].min(), "last": raw["date_received"].max(),
                                 "raw_pairs_seen": int(raw[["product_class", "issue"]].drop_duplicates().shape[0]),
                                 **coverage(raw)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    t = result["drift"]["test"]
    print(f"extract rows {result['extract']['rows']} dropped {result['extract']['rows_dropped']}")
    print(f"test rows with a raw issue name unseen in train {t['raw_issue']['unseen_share']:.3f}, "
          f"with a stable issue unseen in train {t['stable_issue']['unseen_share']:.3f}")


if __name__ == "__main__":
    main()
