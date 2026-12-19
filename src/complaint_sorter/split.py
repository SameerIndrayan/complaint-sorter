"""forward in time train, validation and test windows, plus a random split for contrast"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Window:
    name: str
    start: str  # inclusive yyyy-mm-dd
    end: str  # inclusive yyyy-mm-dd


# the mirror ends on 2024-02-09 so the newest months are the test window
WINDOWS = (
    Window("train", "2020-01-01", "2023-06-30"),
    Window("val", "2023-07-01", "2023-09-30"),
    Window("test", "2023-10-01", "2024-02-09"),
)


def check_windows(windows: tuple[Window, ...]) -> None:
    """windows must be in order and must not overlap"""
    for a, b in zip(windows, windows[1:]):
        if not (a.start <= a.end < b.start <= b.end):
            raise ValueError(f"windows {a.name} and {b.name} overlap or are out of order")


def time_split(df: pd.DataFrame, windows: tuple[Window, ...] = WINDOWS) -> dict[str, pd.DataFrame]:
    """cut df by date_received into the named windows, rows outside every window are dropped"""
    check_windows(windows)
    d = df["date_received"].astype(str).str.slice(0, 10)  # iso strings compare like dates
    return {
        w.name: df[(d >= w.start) & (d <= w.end)].reset_index(drop=True)
        for w in windows
    }


def random_split(df: pd.DataFrame, sizes: dict[str, int], label: str, seed: int = 0) -> dict[str, pd.DataFrame]:
    """same window sizes as the time split but drawn at random, stratified on label

    only used to show how much a random split flatters the scores
    """
    pool = df.reset_index(drop=True)
    rest, test = train_test_split(pool, test_size=sizes["test"], stratify=pool[label], random_state=seed)
    train, val = train_test_split(rest, test_size=sizes["val"], stratify=rest[label], random_state=seed)
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True), "test": test.reset_index(drop=True)}


def describe(parts: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """rows and date range per part, for the report"""
    return {
        name: {
            "rows": int(len(p)),
            "first": str(p["date_received"].min()) if len(p) else None,
            "last": str(p["date_received"].max()) if len(p) else None,
        }
        for name, p in parts.items()
    }
