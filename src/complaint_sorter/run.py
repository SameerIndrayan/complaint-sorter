"""end to end: extract -> labels -> clean -> time split -> tf-idf baseline -> metrics on test"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.clean import clean_text
from complaint_sorter.evaluate import summarize, top_k_accuracy
from complaint_sorter.labels import CLASSES, add_labels
from complaint_sorter.split import WINDOWS, describe, time_split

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
                       max_features: int = 100_000) -> tuple[TfidfBaseline, dict]:
    """fit on the train window, score the validation and test windows"""
    df = df.assign(text=[clean_text(t, mode) for t in df["narrative"]])
    parts = time_split(df, WINDOWS)
    model = TfidfBaseline(alpha=alpha, max_features=max_features)
    t0 = time.perf_counter()
    model.fit(parts["train"]["text"].tolist(), parts["train"]["product_class"].tolist())
    train_seconds = time.perf_counter() - t0
    result = {
        "model": "tfidf_logreg",
        "target": "product_class",
        "redaction_mode": mode,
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--mode", default="mask", choices=["keep", "mask", "drop"])
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--model-out", default="artifacts/baseline.joblib")
    ap.add_argument("--results", default="docs/results/baseline_product.json")
    args = ap.parse_args(argv)

    model, result = train_and_evaluate(load_extract(args.data), args.mode, args.alpha)
    result["data"] = args.data
    model.save(args.model_out)
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(result, indent=2) + "\n")
    print(format_table(result))
    print(f"test accuracy {result['test']['accuracy']:.3f} top-3 {result['test']['top3_accuracy']:.3f} "
          f"train {result['train_seconds']:.1f}s")


if __name__ == "__main__":
    main()
