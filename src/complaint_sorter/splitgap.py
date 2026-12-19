"""split gap: score the same baseline on the time split and on random splits with the same window sizes"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import pandas as pd

from complaint_sorter.ablation import ids_fingerprint
from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.clean import clean_text
from complaint_sorter.run import DEFAULT_DATA, choose_settings, evaluate_model, load_extract
from complaint_sorter.split import WINDOWS, describe, random_split, time_split
from complaint_sorter.tune import DEFAULT_OUT as DEFAULT_TUNING

DEFAULT_OUT = "docs/results/split_gap.json"
DEFAULT_SEEDS = (0, 1, 2, 3, 4)


def unseen_name_share(train: pd.DataFrame, test: pd.DataFrame) -> float:
    """share of test complaints whose raw cfpb product name never shows up in train"""
    seen = set(train["product"])
    return float((~test["product"].isin(seen)).mean()) if len(test) else 0.0


def accuracy_by_name_seen(train: pd.DataFrame, test: pd.DataFrame, pred) -> dict:
    """test accuracy for complaints whose raw product name is in train vs ones whose name is new"""
    seen = test["product"].isin(set(train["product"]))
    ok = test["product_class"].to_numpy() == pred
    out = {}
    for key, mask in (("seen_name", seen.to_numpy()), ("new_name", ~seen.to_numpy())):
        out[key] = {"n": int(mask.sum()), "accuracy": float(ok[mask].mean()) if mask.any() else None}  # none when the group is empty
    return out


def score_parts(parts: dict[str, pd.DataFrame], settings: dict, max_features: int) -> dict:
    """fit on train, score val and test, same code path for both kinds of split"""
    model = TfidfBaseline(max_features=max_features, **settings)
    model.fit(parts["train"]["text"].tolist(), parts["train"]["product_class"].tolist())
    out = {
        "split": describe(parts),
        "row_ids": {name: ids_fingerprint(p["complaint_id"]) for name, p in parts.items()},
        "test_unseen_product_name_share": unseen_name_share(parts["train"], parts["test"]),
        "test_accuracy_by_name": accuracy_by_name_seen(parts["train"], parts["test"],
                                                       model.predict(parts["test"]["text"].tolist())),
    }
    for name in ("val", "test"):
        p = parts[name]
        s = evaluate_model(model, p["text"].tolist(), p["product_class"].tolist())
        out[name] = {
            "n": s["n"],
            "macro_f1": s["macro_f1"],
            "accuracy": s["accuracy"],
            "top3_accuracy": s["top3_accuracy"],
            "per_class_f1": {r["class"]: r["f1"] for r in s["per_class"]},
        }
    return out


def split_gap(df: pd.DataFrame, settings: dict, seeds: tuple[int, ...] = DEFAULT_SEEDS,
              mode: str = "mask", max_features: int = 100_000) -> dict:
    """time split once, random split once per seed, gap is random minus time"""
    df = df.assign(text=[clean_text(t, mode) for t in df["narrative"]])
    timed = time_split(df, WINDOWS)
    sizes = {name: len(p) for name, p in timed.items()}
    pool = pd.concat([timed[n] for n in ("train", "val", "test")], ignore_index=True)  # only rows the time split uses so both draw from the same complaints
    result = {
        "target": "product_class",
        "redaction_mode": mode,
        "settings": dict(settings),
        "max_features": max_features,
        "sizes": sizes,
        "time": score_parts(timed, settings, max_features),
        "random": {},
    }
    t = result["time"]
    print(f"time   val {t['val']['macro_f1']:.4f} test {t['test']['macro_f1']:.4f}")
    for seed in seeds:
        parts = random_split(pool, sizes, "product_class", seed=seed)
        result["random"][str(seed)] = r = score_parts(parts, settings, max_features)
        print(f"seed {seed} val {r['val']['macro_f1']:.4f} test {r['test']['macro_f1']:.4f}")
    result["summary"] = summarize_gap(result)
    return result


def summarize_gap(result: dict) -> dict:
    """mean and range of the random runs and the gap to the time split per metric"""
    out = {}
    for window in ("val", "test"):
        for metric in ("macro_f1", "accuracy", "top3_accuracy"):
            vals = [r[window][metric] for r in result["random"].values()]
            time_val = result["time"][window][metric]
            mean = statistics.fmean(vals)
            out[f"{window}_{metric}"] = {
                "time": time_val,
                "random_mean": mean,
                "random_min": min(vals),
                "random_max": max(vals),
                "random_sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,  # sample sd across seeds
                "gap": mean - time_val,  # positive means the random split looks better
                "gap_min": min(vals) - time_val,  # smallest gap over the seeds
            }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--tuning", default=DEFAULT_TUNING, help="tuning.json whose best setting both splits use")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    settings, source = choose_settings(args.tuning)
    result = split_gap(load_extract(args.data), settings, tuple(args.seeds))
    result["data"] = args.data
    result["settings_from"] = source
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    g = result["summary"]["test_macro_f1"]
    print(f"test macro f1 time {g['time']:.4f} random mean {g['random_mean']:.4f} gap {g['gap']:+.4f}")


if __name__ == "__main__":
    main()
