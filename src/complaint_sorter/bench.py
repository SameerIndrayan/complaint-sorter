"""time the saved baseline on the test window: one-at-a-time latency and batch throughput"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.clean import clean_text
from complaint_sorter.run import DEFAULT_DATA, load_extract
from complaint_sorter.split import time_split


def latency_stats(seconds: list[float]) -> dict:
    """p50, p95 and mean in milliseconds"""
    ms = np.asarray(seconds) * 1000.0
    return {
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "mean_ms": float(ms.mean()),
        "n": int(ms.size),
    }


def time_single(model: TfidfBaseline, texts: list[str], warmup: int = 5) -> list[float]:
    """seconds per call when complaints arrive one by one, like the app"""
    for t in texts[:warmup]:
        model.top_k([t])  # first calls pay for lazy setup
    out = []
    for t in texts:
        t0 = time.perf_counter()
        model.top_k([t], k=3)
        out.append(time.perf_counter() - t0)
    return out


def time_batch(model: TfidfBaseline, texts: list[str], repeats: int = 3) -> float:
    """best complaints per second over a few full passes"""
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.top_k(texts, k=3)
        best = min(best, time.perf_counter() - t0)
    return len(texts) / best


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--model", default="artifacts/baseline.joblib")
    ap.add_argument("--results", default="docs/results/baseline_product.json")
    ap.add_argument("--single", type=int, default=300, help="how many complaints to time one at a time")
    ap.add_argument("--out", default="docs/results/bench.json")
    args = ap.parse_args(argv)

    if not Path(args.model).exists():
        raise SystemExit(f"no model at {args.model}, run python -m complaint_sorter.run first")
    model = TfidfBaseline.load(args.model)
    run = json.loads(Path(args.results).read_text())
    test = time_split(load_extract(args.data))["test"]
    texts = [clean_text(t, run["redaction_mode"]) for t in test["narrative"]]

    single = latency_stats(time_single(model, texts[: args.single]))
    batch = time_batch(model, texts)
    report = {
        "model": run["model"],
        "data": args.data,
        "test_rows": len(texts),
        "test_macro_f1": run["test"]["macro_f1"],
        "test_accuracy": run["test"]["accuracy"],
        "test_top3_accuracy": run["test"]["top3_accuracy"],
        "train_seconds": run["train_seconds"],
        "single_latency": single,
        "batch_per_second": batch,
        "machine": {"python": platform.python_version(), "system": platform.system(),
                    "arch": platform.machine(), "cpus": os.cpu_count()},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print("| metric | value |\n|---|---|")
    print(f"| test macro f1 | {report['test_macro_f1']:.3f} |")
    print(f"| test accuracy | {report['test_accuracy']:.3f} |")
    print(f"| test top-3 accuracy | {report['test_top3_accuracy']:.3f} |")
    print(f"| train time (s) | {report['train_seconds']:.1f} |")
    print(f"| latency p50 / p95 (ms, one complaint) | {single['p50_ms']:.2f} / {single['p95_ms']:.2f} |")
    print(f"| batch throughput (complaints/s) | {batch:.0f} |")


if __name__ == "__main__":
    main()
