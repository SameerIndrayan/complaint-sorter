"""paired bootstrap on the test window: 95 percent interval for macro f1 of tf-idf and bert and for their difference"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from complaint_sorter.bench import MODELS, load_model
from complaint_sorter.clean import clean_text
from complaint_sorter.evaluate import paired_bootstrap
from complaint_sorter.labels import CLASSES
from complaint_sorter.run import DEFAULT_DATA, load_extract
from complaint_sorter.split import time_split

DEFAULT_OUT = "docs/results/bootstrap.json"


def paired_counts(truth: Sequence[str], pred_a: Sequence[str], pred_b: Sequence[str]) -> dict:
    """2x2 table of right and wrong per complaint, the rows where only one model is right are what moves the gap"""
    t, a, b = np.asarray(truth), np.asarray(pred_a), np.asarray(pred_b)
    ra, rb = a == t, b == t
    return {
        "both_right": int((ra & rb).sum()),
        "only_a_right": int((ra & ~rb).sum()),
        "only_b_right": int((~ra & rb).sum()),
        "both_wrong": int((~ra & ~rb).sum()),
        "same_prediction": int((a == b).sum()),  # agree even when both are wrong
    }


def compare(test: pd.DataFrame, models: dict, n_boot: int = 10_000, seed: int = 0, level: float = 0.95) -> dict:
    """models maps name to (model, run json), exactly two, first one is a in a minus b"""
    if len(models) != 2:
        raise ValueError(f"need exactly two models, got {list(models)}")
    truth = test["product_class"].tolist()
    preds, runs = {}, {}
    for name, (model, run) in models.items():
        texts = [clean_text(t, run["redaction_mode"]) for t in test["narrative"]]  # same cleaning the model trained on
        preds[name] = [str(p) for p in model.predict(texts)]
        runs[name] = run
    a, b = list(models)
    boot = paired_bootstrap(truth, preds[a], preds[b], CLASSES, n_boot=n_boot, seed=seed, level=level)
    out = {
        "a": a,
        "b": b,
        "test_rows": len(truth),
        "method": "paired percentile bootstrap over test complaints, both models scored on the same resampled rows",
        "bootstrap": boot,
        "paired_counts": paired_counts(truth, preds[a], preds[b]),
        "run_json_macro_f1": {n: runs[n]["test"]["macro_f1"] for n in (a, b)},  # what run.py and transformer.py wrote
    }
    out["matches_run_json"] = bool(
        abs(boot["a"]["point"] - runs[a]["test"]["macro_f1"]) < 1e-9
        and abs(boot["b"]["point"] - runs[b]["test"]["macro_f1"]) < 1e-9)  # false means the saved model is not the one in the json
    return out


def format_table(result: dict) -> str:
    """markdown table, the readme one is pasted from this"""
    boot = result["bootstrap"]
    pct = round(boot["level"] * 100)
    lines = [f"| test window macro F1 | point | {pct} percent interval | bootstrap sd |", "|---|---|---|---|"]
    for key, label in (("a", result["a"]), ("b", result["b"]), ("diff", f"{result['a']} minus {result['b']}")):
        r = boot[key]
        f = "+.4f" if key == "diff" else ".4f"  # sign only matters for the gap
        lines.append(f"| {label} | {r['point']:{f}} | {r['low']:{f}} to {r['high']:{f}} | {r['se']:.4f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--model", help="saved tf-idf model, default artifacts/baseline.joblib")
    ap.add_argument("--results", help="tf-idf run json, default docs/results/baseline_product.json")
    ap.add_argument("--bert-model", help="saved bert folder, default artifacts/bert_product")
    ap.add_argument("--bert-results", help="bert run json, default docs/results/bert_product.json")
    ap.add_argument("--n-boot", type=int, default=10_000, help="number of resamples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=float, default=0.95)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    paths = {"tfidf": (args.model, args.results), "bert": (args.bert_model, args.bert_results)}
    models = {}
    for name in ("tfidf", "bert"):  # tfidf first so the difference is tfidf minus bert
        model_path = paths[name][0] or MODELS[name]["model"]
        results_path = paths[name][1] or MODELS[name]["results"]
        if not Path(model_path).exists():
            raise SystemExit(f"no {name} model at {model_path}, train it first")
        models[name] = (load_model(name, model_path), json.loads(Path(results_path).read_text()))
    test = time_split(load_extract(args.data))["test"]
    result = compare(test, models, args.n_boot, args.seed, args.level)
    result["data"] = args.data
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(format_table(result))
    c = result["paired_counts"]
    print(f"only tfidf right {c['only_a_right']}  only bert right {c['only_b_right']}  "
          f"share of resamples tfidf ahead {result['bootstrap']['diff']['share_a_better']:.3f}  "
          f"matches run json {result['matches_run_json']}")


if __name__ == "__main__":
    main()
