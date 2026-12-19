"""per-class precision, recall and f1 from a confusion matrix, plus top-k accuracy

written out by hand instead of calling sklearn.metrics so every number in the
report can be traced back to counts in one matrix
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def confusion(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    """rows are the true class, columns the predicted class, in labels order"""
    index = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        cm[index[t], index[p]] += 1  # unknown labels raise a keyerror on purpose
    return cm


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0  # zero division counts as 0 like sklearn zero_division=0


def per_class(cm: np.ndarray, labels: Sequence[str]) -> list[dict]:
    """precision, recall, f1 and support for each class"""
    out = []
    for i, lab in enumerate(labels):
        tp = cm[i, i]
        predicted = cm[:, i].sum()  # everything the model put in this class
        actual = cm[i, :].sum()  # everything that really is this class
        p = _safe_div(tp, predicted)
        r = _safe_div(tp, actual)
        f1 = _safe_div(2 * p * r, p + r)
        out.append({"class": lab, "precision": p, "recall": r, "f1": f1, "support": int(actual)})
    return out


def summarize(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> dict:
    """accuracy, macro and weighted f1, per-class rows and the matrix itself"""
    cm = confusion(y_true, y_pred, labels)
    rows = per_class(cm, labels)
    support = np.array([r["support"] for r in rows])
    f1 = np.array([r["f1"] for r in rows])
    return {
        "n": int(cm.sum()),
        "accuracy": _safe_div(np.trace(cm), cm.sum()),
        "macro_f1": float(f1.mean()),  # every class counts the same
        "weighted_f1": _safe_div((f1 * support).sum(), support.sum()),  # big classes count more
        "per_class": rows,
        "labels": list(labels),
        "confusion": cm.tolist(),
    }


def top_k_accuracy(y_true: Sequence[str], ranked: Sequence[Sequence[str]], k: int) -> float:
    """share of rows whose true class is among the first k ranked guesses"""
    hits = sum(1 for t, r in zip(y_true, ranked, strict=True) if t in list(r)[:k])
    return _safe_div(hits, len(y_true))
