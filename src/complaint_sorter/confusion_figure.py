"""row normalised confusion matrix figures for the test window, drawn from the saved results json, no model is loaded or retrained"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

DEFAULT_RESULTS = {"tfidf": "docs/results/baseline_product.json", "bert": "docs/results/bert_product.json"}
DEFAULT_FIG_DIR = "docs/figures"
DEFAULT_OUT = "docs/results/confusion.json"
TITLES = {"tfidf": "tuned TF-IDF SVM", "bert": "small BERT"}
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # one blue hue light to dark, 0 is plain white
DARK_TEXT, LIGHT_TEXT = "#1f1f1f", "#ffffff"


def row_normalise(cm: Sequence[Sequence[int]]) -> np.ndarray:
    """each row divided by its total so a cell is the share of that true class sent to that column"""
    cm = np.asarray(cm, dtype=float)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"confusion matrix must be square, got shape {cm.shape}")
    if (cm < 0).any():
        raise ValueError("confusion matrix has a negative count")
    totals = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, totals, out=np.zeros_like(cm), where=totals > 0)  # a class with no test rows stays all 0, not nan


def top_swaps(cm: Sequence[Sequence[int]], labels: Sequence[str], k: int = 5) -> list[dict]:
    """the k biggest off diagonal cells, largest count first, ties keep matrix order"""
    counts = np.asarray(cm, dtype=int)
    shares = row_normalise(counts)
    cells = [(int(counts[i, j]), i, j) for i in range(len(labels)) for j in range(len(labels)) if i != j and counts[i, j] > 0]
    cells.sort(key=lambda c: -c[0])  # stable sort so equal counts stay in row then column order
    return [{"true": labels[i], "predicted": labels[j], "count": n, "share_of_true": float(shares[i, j]),
             "true_total": int(counts[i].sum())} for n, i, j in cells[:k]]


def cell_text(cm: Sequence[Sequence[int]]) -> list[list[str]]:
    """whole percent of the row in each cell, blank where the count is 0 so the empty cells stay quiet"""
    counts = np.asarray(cm, dtype=int)
    shares = row_normalise(counts)
    return [[f"{shares[i, j] * 100:.0f}" if counts[i, j] else "" for j in range(counts.shape[1])]
            for i in range(counts.shape[0])]


def plot_confusion(cm: Sequence[Sequence[int]], labels: Sequence[str], path: str | Path, title: str) -> list[list[str]]:
    """heatmap of the row shares with the percent written in each non empty cell, returns the cell texts it drew"""
    import matplotlib
    matplotlib.use("Agg")  # no window, ci has no display
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    if len(labels) != len(cm):
        raise ValueError(f"{len(labels)} labels for a {len(cm)} row matrix")
    shares = row_normalise(cm)
    texts = cell_text(cm)
    n = len(labels)
    names = [lab.replace("_", " ") for lab in labels]  # class ids read better with spaces
    size = max(3.2, 0.55 * n + 2.2)  # 3 classes stay readable, 10 classes get room for the names
    fig, ax = plt.subplots(figsize=(size + 0.9, size))
    cmap = LinearSegmentedColormap.from_list("blues", RAMP)
    im = ax.imshow(shares, cmap=cmap, vmin=0, vmax=1)  # fixed 0 to 1 so both models share one scale
    ax.set_xticks(range(n), names, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(n), names, fontsize=9)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(title, fontsize=11)
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#ffffff", lw=2)  # thin white gap between cells
    ax.tick_params(which="minor", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    for i in range(n):
        for j in range(n):
            if texts[i][j]:
                color = LIGHT_TEXT if shares[i, j] > 0.5 else DARK_TEXT  # white text only on the dark cells
                weight = "bold" if i == j else "normal"  # diagonal is the recall of the class
                ax.text(j, i, texts[i][j], ha="center", va="center", fontsize=8, color=color, fontweight=weight)
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, format=PercentFormatter(1.0))  # ticks in percent like the cells
    bar.set_label("percent of the true class, each row sums to 100")
    bar.outline.set_visible(False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return texts


def describe(run: dict) -> dict:
    """the test window matrix from one run json plus its row shares and biggest swaps"""
    test = run["test"]
    cm, labels = test["confusion"], test["labels"]
    return {"model": run.get("model"), "n": int(np.asarray(cm).sum()), "labels": labels,
            "row_share": np.round(row_normalise(cm), 4).tolist(), "top_swaps": top_swaps(cm, labels, k=5)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", help="tf-idf run json, default docs/results/baseline_product.json")
    ap.add_argument("--bert-results", help="bert run json, default docs/results/bert_product.json")
    ap.add_argument("--models", default="tfidf,bert", help="comma list")
    ap.add_argument("--fig-dir", default=DEFAULT_FIG_DIR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    paths = {"tfidf": args.results or DEFAULT_RESULTS["tfidf"], "bert": args.bert_results or DEFAULT_RESULTS["bert"]}
    out = {"window": "test", "normalised": "by row, each true class sums to 1", "models": {}}
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        if name not in paths:
            raise SystemExit(f"unknown model {name}, pick from {sorted(paths)}")
        if not Path(paths[name]).exists():
            raise SystemExit(f"no results json at {paths[name]}, run the model first")
        run = json.loads(Path(paths[name]).read_text())
        d = describe(run)
        d["results"] = paths[name]
        fig = Path(args.fig_dir) / f"confusion_{name}.png"
        plot_confusion(run["test"]["confusion"], d["labels"], fig, f"{TITLES[name]}, test window ({d['n']:,} complaints)")
        d["figure"] = str(fig)
        out["models"][name] = d
        print(f"{name}: {fig}")
        for s in d["top_swaps"]:
            print(f"  {s['true']} -> {s['predicted']}: {s['count']} of {s['true_total']} ({s['share_of_true']:.1%})")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
