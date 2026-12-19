"""end to end: extract -> labels -> clean -> time split -> tf-idf product model and per product issue models -> metrics on test"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from complaint_sorter.baseline import CLASSIFIERS, FEATURE_SETS, TfidfBaseline
from complaint_sorter.clean import clean_text
from complaint_sorter.evaluate import summarize, top_k_accuracy
from complaint_sorter.issue_model import ISSUE_GRID, format_issue_table, train_and_evaluate_issues
from complaint_sorter.labels import CLASSES, add_labels
from complaint_sorter.split import WINDOWS, describe, time_split
from complaint_sorter.tune import DEFAULT_OUT as DEFAULT_TUNING
from complaint_sorter.tune import load_best

DEFAULT_DATA = "data/extract/complaints_sample.csv.gz"


def load_extract(path: str | Path = DEFAULT_DATA) -> pd.DataFrame:
    """read the committed extract and attach the stable product class"""
    df = pd.read_csv(path, dtype={"complaint_id": "int64"}, keep_default_na=False, na_values=[""])
    return add_labels(df)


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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--mode", default="mask", choices=["keep", "mask", "drop"])
    ap.add_argument("--tuning", default=DEFAULT_TUNING, help="tuning.json whose best setting is used")
    ap.add_argument("--alpha", type=float, help="override the tuned alpha")
    ap.add_argument("--features", choices=FEATURE_SETS, help="override the tuned feature set")
    ap.add_argument("--classifier", choices=CLASSIFIERS, help="override the tuned classifier")
    ap.add_argument("--model-out", default="artifacts/baseline.joblib")
    ap.add_argument("--results", default="docs/results/baseline_product.json")
    ap.add_argument("--issue-model-out", default="artifacts/issue_models.joblib")
    ap.add_argument("--issue-results", default="docs/results/issue_model.json")
    ap.add_argument("--skip-issues", action="store_true", help="only train the product model")
    args = ap.parse_args(argv)

    settings, source = choose_settings(args.tuning, args.alpha, args.features, args.classifier)
    df = load_extract(args.data)
    model, result = train_and_evaluate(df, args.mode, **settings)
    result["data"] = args.data
    result["settings_from"] = source
    model.save(args.model_out)
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(result, indent=2) + "\n")
    print(format_table(result))
    print(f"test accuracy {result['test']['accuracy']:.3f} top-3 {result['test']['top3_accuracy']:.3f} "
          f"train {result['train_seconds']:.1f}s")
    if args.skip_issues:
        return
    router, issue_result = train_and_evaluate_issues(df, model, args.mode, ISSUE_GRID)  # product model routes, issue model picks the queue inside it
    issue_result["data"] = args.data
    router.save(args.issue_model_out)
    Path(args.issue_results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.issue_results).write_text(json.dumps(issue_result, indent=2) + "\n")
    print(format_issue_table(issue_result))


if __name__ == "__main__":
    main()
