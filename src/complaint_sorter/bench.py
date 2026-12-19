"""time the saved tf-idf and bert models on the test window: one-at-a-time latency, batch throughput and train time"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from complaint_sorter.clean import clean_text
from complaint_sorter.run import DEFAULT_DATA, load_extract
from complaint_sorter.split import time_split

MODELS = {
    "tfidf": {"model": "artifacts/baseline.joblib", "results": "docs/results/baseline_product.json"},
    "bert": {"model": "artifacts/bert_product", "results": "docs/results/bert_product.json"},
}  # saved model and the run json that holds its scores and train time


class Ranker(Protocol):
    """anything with top_k, both TfidfBaseline and BertClassifier fit"""

    def top_k(self, texts: Sequence[str], k: int = 3) -> list[list[tuple[str, float]]]: ...


def latency_stats(seconds: list[float]) -> dict:
    """p50, p95 and mean in milliseconds"""
    ms = np.asarray(seconds) * 1000.0
    return {
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "mean_ms": float(ms.mean()),
        "n": int(ms.size),
    }


def time_single(model: Ranker, texts: list[str], warmup: int = 5,
                clock: Callable[[], float] = time.perf_counter) -> list[float]:
    """seconds per call when complaints arrive one by one, like the app"""
    for t in texts[:warmup]:
        model.top_k([t])  # first calls pay for lazy setup
    out = []
    for t in texts:
        t0 = clock()
        model.top_k([t], k=3)
        out.append(clock() - t0)
    return out


def time_batch(model: Ranker, texts: list[str], repeats: int = 3,
               clock: Callable[[], float] = time.perf_counter) -> float:
    """best complaints per second over a few full passes"""
    best = float("inf")
    for _ in range(repeats):
        t0 = clock()
        model.top_k(texts, k=3)
        best = min(best, clock() - t0)
    return len(texts) / best


def bench_model(model: Ranker, texts: list[str], run: dict, single: int = 300, repeats: int = 3,
                clock: Callable[[], float] = time.perf_counter) -> dict:
    """scores and train time from the run json next to latency and throughput measured here"""
    if not texts:
        raise ValueError("no texts to time")
    return {
        "model": run["model"],
        "redaction_mode": run["redaction_mode"],
        "test_macro_f1": run["test"]["macro_f1"],
        "test_accuracy": run["test"]["accuracy"],
        "test_top3_accuracy": run["test"]["top3_accuracy"],
        "train_seconds": run["train_seconds"],  # measured by run.py or transformer.py when the model was trained
        "single_latency": latency_stats(time_single(model, texts[:single], clock=clock)),
        "batch_per_second": time_batch(model, texts, repeats=repeats, clock=clock),
    }


def load_model(name: str, path: str) -> Ranker:
    """imports inside so a tf-idf only bench does not load torch"""
    if name == "tfidf":
        from complaint_sorter.baseline import TfidfBaseline
        return TfidfBaseline.load(path)
    if name == "bert":
        from complaint_sorter.transformer import BertClassifier
        return BertClassifier.load(path)
    raise ValueError(f"unknown model {name}, pick from {sorted(MODELS)}")


def format_table(report: dict) -> str:
    """markdown table with one column per model, the readme table is pasted from this"""
    rows = report["models"]
    head = "| metric (test window) | " + " | ".join(rows) + " |"
    lines = [head, "|---" * (len(rows) + 1) + "|"]
    cells = [
        ("macro F1", lambda r: f"{r['test_macro_f1']:.3f}"),
        ("accuracy", lambda r: f"{r['test_accuracy']:.3f}"),
        ("top-3 accuracy", lambda r: f"{r['test_top3_accuracy']:.3f}"),
        ("training time", lambda r: f"{r['train_seconds']:.1f} s"),
        ("latency, one complaint at a time, p50 / p95",
         lambda r: f"{r['single_latency']['p50_ms']:.2f} ms / {r['single_latency']['p95_ms']:.2f} ms"),
        ("batch throughput", lambda r: f"{r['batch_per_second']:,.0f} complaints/s"),
        ("time to score the test window in batch", lambda r: f"{report['test_rows'] / r['batch_per_second']:.2f} s"),
    ]
    for label, cell in cells:
        lines.append(f"| {label} | " + " | ".join(cell(r) for r in rows.values()) + " |")
    return "\n".join(lines)


def machine_info() -> dict:
    info = {"python": platform.python_version(), "system": platform.system(), "arch": platform.machine(),
            "cpus": os.cpu_count()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()  # bert speed depends a lot on this
    except ImportError:
        pass
    return info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--model", help="saved tf-idf model, default artifacts/baseline.joblib")
    ap.add_argument("--results", help="tf-idf run json, default docs/results/baseline_product.json")
    ap.add_argument("--bert-model", help="saved bert folder, default artifacts/bert_product")
    ap.add_argument("--bert-results", help="bert run json, default docs/results/bert_product.json")
    ap.add_argument("--single", type=int, default=300, help="how many complaints to time one at a time")
    ap.add_argument("--repeats", type=int, default=3, help="full batch passes, the fastest counts")
    ap.add_argument("--threads", type=int, default=0, help="torch cpu threads, 0 leaves the torch default")
    ap.add_argument("--out", default="docs/results/bench.json")
    args = ap.parse_args(argv)

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    paths = {"tfidf": (args.model, args.results), "bert": (args.bert_model, args.bert_results)}
    test = time_split(load_extract(args.data))["test"]
    report = {"data": args.data, "test_rows": int(len(test)), "single_n": args.single, "repeats": args.repeats,
              "models": {}}
    for name in args.models:
        model_path = paths[name][0] or MODELS[name]["model"]
        results_path = paths[name][1] or MODELS[name]["results"]
        if not Path(model_path).exists():
            raise SystemExit(f"no {name} model at {model_path}, train it first or leave it out with --models")
        run = json.loads(Path(results_path).read_text())
        texts = [clean_text(t, run["redaction_mode"]) for t in test["narrative"]]  # same cleaning the model trained on
        print(f"timing {name} ...", flush=True)
        report["models"][name] = bench_model(load_model(name, model_path), texts, run, args.single, args.repeats)
    report["machine"] = machine_info()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(format_table(report))


if __name__ == "__main__":
    main()
