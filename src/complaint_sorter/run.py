"""end to end: extract -> labels -> clean -> time split -> tf-idf product model and per product issue models -> metrics on test

with --full it reads every 2020 to 2024 complaint from the downloaded parquet shards instead of the extract
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import pandas as pd

from complaint_sorter.baseline import CLASSIFIERS, FEATURE_SETS, TfidfBaseline
from complaint_sorter.clean import clean_text
from complaint_sorter.evaluate import summarize, top_k_accuracy
from complaint_sorter.fetch import load_window
from complaint_sorter.issue_model import ISSUE_GRID, format_issue_table, train_and_evaluate_issues
from complaint_sorter.labels import CLASSES, add_labels
from complaint_sorter.split import WINDOWS, describe, time_split
from complaint_sorter.tune import DEFAULT_OUT as DEFAULT_TUNING
from complaint_sorter.tune import load_best

DEFAULT_DATA = "data/extract/complaints_sample.csv.gz"
DEFAULT_RAW = "data/raw"
DEFAULT_ISSUE_RESULTS = "docs/results/issue_model.json"
PATHS = {  # output paths per dataset, full results never overwrite the extract ones
    "extract": {"model_out": "artifacts/baseline.joblib", "results": "docs/results/baseline_product.json",
                "issue_model_out": "artifacts/issue_models.joblib", "issue_results": DEFAULT_ISSUE_RESULTS},
    "full": {"model_out": "artifacts/full/baseline.joblib", "results": "docs/results/full/baseline_product.json",
             "issue_model_out": "artifacts/full/issue_models.joblib", "issue_results": "docs/results/full/issue_model.json"},
}


def load_extract(path: str | Path = DEFAULT_DATA) -> pd.DataFrame:
    """read the committed extract and attach the stable product class"""
    df = pd.read_csv(path, dtype={"complaint_id": "int64"}, keep_default_na=False, na_values=[""])
    return add_labels(df)


def load_full(raw_dir: str | Path = DEFAULT_RAW) -> pd.DataFrame:
    """every complaint in the split windows from the parquet shards, same cleaning and labels as the extract, no sampling"""
    paths = sorted(Path(raw_dir).glob("has-text-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet shards in {raw_dir}, run python -m complaint_sorter.fetch first")
    return add_labels(load_window(paths, WINDOWS[0].start, WINDOWS[-1].end))  # same window edges as the time split


def cap_train(df: pd.DataFrame, max_rows: int | None, seed: int = 0) -> pd.DataFrame:
    """random sample of the train window down to max_rows, val and test rows all kept, the class mix stays natural"""
    d = df["date_received"].astype(str).str.slice(0, 10)
    in_train = (d >= WINDOWS[0].start) & (d <= WINDOWS[0].end)
    if max_rows is None or in_train.sum() <= max_rows:
        return df  # nothing to cut
    keep = df[in_train].sample(n=max_rows, random_state=seed).index  # plain random rows not per class, so credit reporting keeps its share
    out = df[~in_train | df.index.isin(keep)]
    return out.sort_values(["date_received", "complaint_id"]).reset_index(drop=True)


def log(msg: str, t0: float) -> None:
    """stage line with seconds since start, a full run is long enough that you want to see where it is"""
    print(f"[{time.perf_counter() - t0:7.0f}s] {msg}", flush=True)


def class_counts(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """rows per product class in each window, in the fixed class order"""
    parts = time_split(df, WINDOWS)
    return {name: {c: int((p["product_class"] == c).sum()) for c in CLASSES} for name, p in parts.items()}


def peak_memory_gb() -> float:
    """peak resident memory of this process so far"""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if sys.platform == "darwin" else rss * 1024 / 1e9  # bytes on mac, kilobytes on linux


def score_rows(model: TfidfBaseline, df: pd.DataFrame, ids: set[int], mode: str = "mask") -> dict:
    """score the model on the test window rows whose complaint id is in ids"""
    test = time_split(df, WINDOWS)["test"]
    part = test[test["complaint_id"].isin(ids)]
    texts = [clean_text(t, mode) for t in part["narrative"]]
    return evaluate_model(model, texts, part["product_class"].tolist())


def evaluate_model(model: TfidfBaseline, texts: list[str], truth: list[str]) -> dict:
    """summary metrics plus top-3 accuracy for one window"""
    ranked = [[c for c, _ in row] for row in model.top_k(texts, k=3)]
    out = summarize(truth, [r[0] for r in ranked], CLASSES)
    out["top3_accuracy"] = top_k_accuracy(truth, ranked, 3)
    return out


def train_and_evaluate(df: pd.DataFrame, mode: str = "mask", alpha: float = 0.25,
                       max_features: int = 100_000, features: str = "word+char",
                       classifier: str = "logreg") -> tuple[TfidfBaseline, dict]:
    """fit on the train window, score the validation and test windows"""
    df = df.assign(text=[clean_text(t, mode) for t in df["narrative"]])
    parts = time_split(df, WINDOWS)
    model = TfidfBaseline(alpha=alpha, max_features=max_features, features=features, classifier=classifier)
    t0 = time.perf_counter()
    model.fit(parts["train"]["text"].tolist(), parts["train"]["product_class"].tolist())
    train_seconds = time.perf_counter() - t0
    result = {
        "model": f"tfidf_{classifier}",
        "target": "product_class",
        "redaction_mode": mode,
        "classifier": classifier,
        "features": features,
        "alpha": alpha,
        "max_features": max_features,
        "split": describe(parts),
        "train_seconds": train_seconds,
    }
    for name in ("val", "test"):
        part = parts[name]
        result[name] = evaluate_model(model, part["text"].tolist(), part["product_class"].tolist())
    return model, result


def format_table(result: dict, window: str = "test") -> str:
    """markdown table of per-class scores for one window"""
    lines = ["| class | precision | recall | f1 | support |", "|---|---|---|---|---|"]
    for r in result[window]["per_class"]:
        lines.append(f"| {r['class']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['support']} |")
    m = result[window]
    lines.append(f"| macro f1 | | | {m['macro_f1']:.3f} | {m['n']} |")
    return "\n".join(lines)


def choose_settings(tuning_path: str | Path, alpha: float | None = None, features: str | None = None,
                    classifier: str | None = None) -> tuple[dict, str]:
    """tuned setting if there is one, the old fixed one if not, command line flags win over both"""
    best = load_best(tuning_path)
    settings = dict(best) if best else {"classifier": "logreg", "features": "word+char", "alpha": 0.25}  # pre tuning default
    source = str(tuning_path) if best else "default"
    overrides = {"alpha": alpha, "features": features, "classifier": classifier}
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if overrides:
        settings.update(overrides)
        source += " with command line overrides"
    return settings, source


def issue_grid(full: bool, chosen_from: str | Path = DEFAULT_ISSUE_RESULTS) -> list[dict]:
    """the whole grid on the extract, on full data only the setting the extract run picked so it is one fit not eight"""
    if not full or not Path(chosen_from).exists():
        return ISSUE_GRID
    chosen = json.loads(Path(chosen_from).read_text())["chosen"]
    return [{"alpha": chosen["alpha"], "class_weight": chosen["class_weight"]}]


def full_comparisons(model: TfidfBaseline, full_df: pd.DataFrame, extract_path: str | Path, mode: str,
                     settings: dict) -> dict:
    """the same rows scored both ways, so full vs extract numbers are not a change of test set in disguise"""
    extract = load_extract(extract_path)
    extract_ids = set(time_split(extract, WINDOWS)["test"]["complaint_id"])
    full_ids = set(time_split(full_df, WINDOWS)["test"]["complaint_id"])
    small, small_result = train_and_evaluate(extract, mode, **settings)  # same settings, about 10 s
    return {
        "full_model_on_extract_test_rows": score_rows(model, full_df, extract_ids, mode),  # the 1190 rows the extract scores are on
        "extract_model_on_full_test": score_rows(small, full_df, full_ids, mode),  # balanced train data meeting the natural stream
        "extract_model_on_extract_test": small_result["test"],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--full", action="store_true",
                    help="train and score on every 2020 to 2024 complaint in the parquet shards, natural class mix")
    ap.add_argument("--raw-dir", default=DEFAULT_RAW, help="where fetch saved the parquet shards, only read with --full")
    ap.add_argument("--mode", default="mask", choices=["keep", "mask", "drop"])
    ap.add_argument("--tuning", default=DEFAULT_TUNING, help="tuning.json whose best setting is used")
    ap.add_argument("--alpha", type=float, help="override the tuned alpha")
    ap.add_argument("--features", choices=FEATURE_SETS, help="override the tuned feature set")
    ap.add_argument("--classifier", choices=CLASSIFIERS, help="override the tuned classifier")
    ap.add_argument("--model-out", help="default artifacts/baseline.joblib, or artifacts/full/ with --full")
    ap.add_argument("--results", help="default docs/results/baseline_product.json, or docs/results/full/ with --full")
    ap.add_argument("--issue-model-out")
    ap.add_argument("--issue-results")
    ap.add_argument("--skip-issues", action="store_true", help="only train the product model")
    ap.add_argument("--max-train-rows", type=int,
                    help="with --full, random sample of the train window down to this many rows, val and test stay whole")
    ap.add_argument("--issue-chosen", default=DEFAULT_ISSUE_RESULTS, help="extract issue results whose pick --full reuses")
    args = ap.parse_args(argv)
    dataset = "full" if args.full else "extract"
    for key, path in PATHS[dataset].items():
        if getattr(args, key) is None:
            setattr(args, key, path)  # flags win, otherwise the path for this dataset

    t_start = time.perf_counter()
    settings, source = choose_settings(args.tuning, args.alpha, args.features, args.classifier)
    df = load_full(args.raw_dir) if args.full else load_extract(args.data)
    available = class_counts(df) if args.full else None
    if args.full:
        df = cap_train(df, args.max_train_rows)
        log(f"loaded {len(df)} complaints", t_start)
    load_seconds = time.perf_counter() - t_start
    model, result = train_and_evaluate(df, args.mode, **settings)
    if args.full:
        log("product model trained and scored", t_start)
    result["settings_from"] = source
    if args.full:
        result["dataset"] = "full"  # label so nobody mixes these up with the extract numbers
        result["class_mix"] = "natural"
        result["data"] = f"{args.raw_dir} parquet shards, every complaint from {WINDOWS[0].start} to {WINDOWS[-1].end}"
        result["class_counts_available"] = available  # every complaint in the shards per window
        result["class_counts"] = class_counts(df)  # what was used after the train cap
        result["max_train_rows"] = args.max_train_rows
        result["comparisons"] = full_comparisons(model, df, args.data, args.mode, settings)
        log("comparisons with the extract done", t_start)
        result["load_seconds"] = load_seconds
        result["total_seconds"] = time.perf_counter() - t_start
        result["peak_memory_gb"] = peak_memory_gb()
        result["cpu_count"] = os.cpu_count()
    else:
        result["data"] = args.data
    model.save(args.model_out)
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(result, indent=2) + "\n")
    print(format_table(result))
    print(f"test accuracy {result['test']['accuracy']:.3f} top-3 {result['test']['top3_accuracy']:.3f} "
          f"train {result['train_seconds']:.1f}s")
    if args.skip_issues:
        return
    t_issue = time.perf_counter()
    router, issue_result = train_and_evaluate_issues(df, model, args.mode, issue_grid(args.full, args.issue_chosen))  # product model routes, issue model picks the queue inside it
    issue_result["data"] = result["data"]
    if args.full:
        issue_result["dataset"] = "full"
        issue_result["class_mix"] = "natural"
        issue_result["selection"] = f"setting picked on the extract val window, from {args.issue_chosen}"  # one fit, the grid on 950k rows is too slow
        issue_result["max_train_rows"] = args.max_train_rows
        issue_result["total_seconds"] = time.perf_counter() - t_issue
        issue_result["peak_memory_gb"] = peak_memory_gb()
    router.save(args.issue_model_out)
    Path(args.issue_results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.issue_results).write_text(json.dumps(issue_result, indent=2) + "\n")
    print(format_issue_table(issue_result))


if __name__ == "__main__":
    main()
