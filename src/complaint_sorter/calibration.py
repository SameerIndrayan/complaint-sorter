"""does the confidence mean anything: expected calibration error and reliability curves for both saved models on the test window"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from complaint_sorter.bench import MODELS, load_model
from complaint_sorter.clean import clean_text
from complaint_sorter.evaluate import (calibration_bins, check_probabilities, check_top_k, expected_calibration_error,
                                       max_calibration_error)
from complaint_sorter.run import DEFAULT_DATA, load_extract
from complaint_sorter.split import time_split

DEFAULT_OUT = "docs/results/calibration.json"
DEFAULT_FIG_DIR = "docs/figures"
BIN_COUNTS = (5, 10, 15, 20)  # 10 is the headline, the others show how much the bin choice moves ece
LABELS = {"tfidf": "tuned TF-IDF SVM", "bert": "small BERT"}
COLORS = {"tfidf": "#257de0", "bert": "#f47230"}  # blue and orange, checked for colour blind separation
MARKERS = {"tfidf": "o", "bert": "s"}  # shape too so the two are not told apart by colour alone


def brier(proba: np.ndarray, truth_idx: np.ndarray) -> float:
    """mean over rows of the squared distance between the probability row and the one hot truth, 0 is perfect, 2 is worst"""
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(truth_idx)), truth_idx] = 1.0
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def log_loss(proba: np.ndarray, truth_idx: np.ndarray, eps: float = 1e-15) -> float:
    """mean minus log of the probability given to the true class"""
    p = np.clip(proba[np.arange(len(truth_idx)), truth_idx], eps, 1.0)  # a hard 0 on the truth would be infinite
    return float(-np.log(p).mean())


def score_probabilities(proba: np.ndarray, classes: Sequence[str], truth: Sequence[str],
                        bin_counts: Sequence[int] = BIN_COUNTS) -> dict:
    """top label calibration from a probability matrix, columns in classes order"""
    proba = np.asarray(proba, dtype=float)
    check_probabilities(proba)  # every row sums to 1
    index = {c: i for i, c in enumerate(classes)}
    truth_idx = np.array([index[t] for t in truth])  # unknown class raises
    pred_idx = proba.argmax(axis=1)
    conf = proba[np.arange(len(proba)), pred_idx]  # top label confidence, what the app shows
    correct = pred_idx == truth_idx
    out = {
        "n": int(len(conf)),
        "accuracy": float(correct.mean()),
        "mean_confidence": float(conf.mean()),
        "overconfidence": float(conf.mean() - correct.mean()),  # above 0 means sure more often than right
        "ece": {str(b): expected_calibration_error(conf, correct, b) for b in bin_counts},
        "mce_10": max_calibration_error(conf, correct, 10),
        "brier": brier(proba, truth_idx),
        "log_loss": log_loss(proba, truth_idx),
        "bins_10": calibration_bins(conf, correct, 10),
        "confidence_quantiles": {q: float(np.quantile(conf, float(q))) for q in ("0.1", "0.5", "0.9")},
    }
    return out


def sigmoid_breakdown(model, texts: Sequence[str]) -> dict | None:
    """for the calibrated svm only: mean top class probability at each step sklearn takes, to see where confidence is lost"""
    clf = getattr(model, "pipe", None) and model.pipe.named_steps["clf"]
    if not hasattr(clf, "calibrated_classifiers_"):
        return None  # bert or logistic regression, nothing to break down
    x = model.pipe[:-1].transform(list(texts))  # tf-idf features only
    raw, normed = [], []
    for fold in clf.calibrated_classifiers_:  # one svm plus one sigmoid per class for each of the 3 folds
        d = fold.estimator.decision_function(x)
        p = np.column_stack([cal.predict(d[:, i]) for i, cal in enumerate(fold.calibrators)])  # one vs rest sigmoids, rows do not sum to 1
        raw.append(p)
        normed.append(p / p.sum(axis=1, keepdims=True))  # what sklearn does next inside each fold
    raw_sum = np.mean([p.sum(axis=1) for p in raw], axis=0)
    final = np.mean(normed, axis=0)  # average of the folds is what predict_proba returns
    return {
        "folds": len(raw),
        "raw_top_sigmoid_mean": float(np.mean([p.max(axis=1).mean() for p in raw])),
        "raw_row_sum_mean": float(raw_sum.mean()),
        "raw_row_sum_share_above_1": float((raw_sum > 1).mean()),
        "normalised_top_mean_per_fold": [float(p.max(axis=1).mean()) for p in normed],
        "final_top_mean": float(final.max(axis=1).mean()),
    }


def evaluate_model(model, run: dict, test: pd.DataFrame) -> dict:
    """probabilities and top-3 from one saved model on the test window, both checked before anything is scored"""
    texts = [clean_text(t, run["redaction_mode"]) for t in test["narrative"]]  # same cleaning the model trained on
    proba = np.asarray(model.predict_proba(texts), dtype=float)
    ranked = model.top_k(texts, k=3)
    check_top_k(ranked)  # highest first, no class twice
    classes = [str(c) for c in model.classes]
    top1 = [classes[i] for i in proba.argmax(axis=1)]
    if [str(r[0][0]) for r in ranked] != top1:
        raise ValueError("top_k first guess differs from the argmax of predict_proba")
    out = score_probabilities(proba, classes, test["product_class"].tolist())
    out["model"] = run.get("model")
    out["run_json_accuracy"] = run["test"]["accuracy"]
    out["matches_run_json"] = bool(abs(out["accuracy"] - run["test"]["accuracy"]) < 1e-9)  # same model as the tables
    breakdown = sigmoid_breakdown(model, texts)
    if breakdown is not None:
        out["sigmoid_breakdown"] = breakdown
    out["checks"] = {"rows_sum_to_1": True, "top3_sorted": True, "top1_is_argmax": True}  # reached only if all passed
    return out


def plot_reliability(results: dict, path: str | Path, title: str) -> None:
    """reliability curve on top, how many complaints fall in each bin below, one or more models"""
    import matplotlib
    matplotlib.use("Agg")  # no window, ci has no display
    import matplotlib.pyplot as plt

    fig, (ax, axh) = plt.subplots(2, 1, figsize=(6, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="perfect calibration")
    names = list(results)
    width = 0.1 / max(len(names), 1)  # bars side by side inside each bin
    for j, name in enumerate(names):
        r = results[name]
        bins = [b for b in r["bins_10"] if b["count"]]  # empty bins have no point to draw
        x = [b["mean_confidence"] for b in bins]
        y = [b["accuracy"] for b in bins]
        label = f"{LABELS.get(name, name)}, ECE {r['ece']['10']:.3f}"
        ax.plot(x, y, color=COLORS.get(name), marker=MARKERS.get(name, "o"), ms=6, lw=2, label=label)
        lows = np.array([b["low"] for b in r["bins_10"]])
        counts = [b["count"] for b in r["bins_10"]]
        axh.bar(lows + j * width + width / 2, counts, width=width * 0.9, color=COLORS.get(name), label=LABELS.get(name, name))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy in the bin")
    ax.set_title(title, fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(color="#e7e7e7", lw=0.6)
    axh.set_xlabel("top class confidence (10 equal-width bins)")
    axh.set_ylabel("complaints")
    axh.grid(axis="y", color="#e7e7e7", lw=0.6)
    for a in (ax, axh):
        a.spines[["top", "right"]].set_visible(False)
        a.set_axisbelow(True)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def format_table(results: dict) -> str:
    """markdown table, the readme one is pasted from this"""
    names = list(results)
    head = "| test window | " + " | ".join(LABELS.get(n, n) for n in names) + " |"
    lines = [head, "|---" * (len(names) + 1) + "|"]
    rows = [("accuracy", lambda r: f"{r['accuracy']:.3f}"),
            ("mean top class confidence", lambda r: f"{r['mean_confidence']:.3f}"),
            ("ECE, 10 bins", lambda r: f"{r['ece']['10']:.4f}"),
            ("ECE, 5 / 15 / 20 bins", lambda r: f"{r['ece']['5']:.4f} / {r['ece']['15']:.4f} / {r['ece']['20']:.4f}"),
            ("worst bin gap (MCE), 10 bins", lambda r: f"{r['mce_10']:.3f}"),
            ("Brier score", lambda r: f"{r['brier']:.4f}"),
            ("log loss", lambda r: f"{r['log_loss']:.4f}")]
    for label, fmt in rows:
        lines.append(f"| {label} | " + " | ".join(fmt(results[n]) for n in names) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--model", help="saved tf-idf model, default artifacts/baseline.joblib")
    ap.add_argument("--results", help="tf-idf run json, default docs/results/baseline_product.json")
    ap.add_argument("--bert-model", help="saved bert folder, default artifacts/bert_product")
    ap.add_argument("--bert-results", help="bert run json, default docs/results/bert_product.json")
    ap.add_argument("--models", default="tfidf,bert", help="comma list, tfidf only skips torch")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--fig-dir", default=DEFAULT_FIG_DIR)
    args = ap.parse_args(argv)

    paths = {"tfidf": (args.model, args.results), "bert": (args.bert_model, args.bert_results)}
    names = [n.strip() for n in args.models.split(",") if n.strip()]
    windows = time_split(load_extract(args.data))
    test = windows["test"]
    results = {}
    for name in names:
        if name not in MODELS:
            raise SystemExit(f"unknown model {name}, pick from {sorted(MODELS)}")
        model_path = paths[name][0] or MODELS[name]["model"]
        results_path = paths[name][1] or MODELS[name]["results"]
        if not Path(model_path).exists():
            raise SystemExit(f"no {name} model at {model_path}, train it first")
        run = json.loads(Path(results_path).read_text())
        model = load_model(name, model_path)
        results[name] = evaluate_model(model, run, test)
        val = evaluate_model(model, {**run, "test": run["val"]}, windows["val"])  # same checks on the window the settings were picked on
        results[name]["validation"] = {k: val[k] for k in ("n", "accuracy", "mean_confidence", "overconfidence", "ece")}
        plot_reliability({name: results[name]}, Path(args.fig_dir) / f"reliability_{name}.png",
                         f"{LABELS[name]}, test window ({results[name]['n']:,} complaints)")
    if len(results) > 1:
        plot_reliability(results, Path(args.fig_dir) / "reliability_both.png",
                         f"both models, test window ({len(test):,} complaints)")
    out = {"data": args.data, "window": "test", "confidence": "probability of the top class",
           "binning": "equal-width bins on 0 to 1, right closed, a value on an edge goes to the lower bin",
           "models": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(format_table(results))
    for name, r in results.items():
        print(f"{name}: matches run json {r['matches_run_json']}  overconfidence {r['overconfidence']:+.4f}")


if __name__ == "__main__":
    main()
