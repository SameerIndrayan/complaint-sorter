"""per-class precision, recall and f1 from a confusion matrix, top-k accuracy, a paired bootstrap on macro f1
and expected calibration error with equal-width bins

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


def macro_f1_counts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    """macro f1 from per-class counts, last axis is the class, works on a whole stack of resamples at once"""
    denom = 2 * tp + fp + fn  # f1 = 2tp / (2tp + fp + fn), same as 2pr/(p+r)
    present = denom > 0  # class shows up in the truth or the predictions of this resample
    f1 = np.divide(2 * tp, denom, out=np.zeros(denom.shape, dtype=float), where=present)
    return f1.sum(axis=-1) / np.maximum(present.sum(axis=-1), 1)  # absent class left out like sklearn, not a made up 0, on the full test window all 10 are there


def _codes(values: Sequence[str], index: dict[str, int]) -> np.ndarray:
    return np.array([index[v] for v in values], dtype=np.int64)  # unknown labels raise a keyerror like confusion


def _resample_macro_f1(t: np.ndarray, p: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    """macro f1 for each row of idx, one row is one resample of positions"""
    b = idx.shape[0]
    tt, pp = t[idx], p[idx]  # b x n labels for every resample
    hit = tt == pp
    offset = (np.arange(b) * k)[:, None]  # each resample gets its own block of k bins
    true_n = np.bincount((tt + offset).ravel(), minlength=b * k).reshape(b, k)
    pred_n = np.bincount((pp + offset).ravel(), minlength=b * k).reshape(b, k)
    tp = np.bincount((tt + offset)[hit], minlength=b * k).reshape(b, k)
    return macro_f1_counts(tp, pred_n - tp, true_n - tp)


def bootstrap_indices(n: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """n_boot rows of n positions drawn with replacement"""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def percentile_interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """plain percentile interval, 2.5 and 97.5 percent for level 0.95"""
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(samples, [tail, 100.0 - tail])
    return float(low), float(high)


def paired_bootstrap(y_true: Sequence[str], pred_a: Sequence[str], pred_b: Sequence[str], labels: Sequence[str],
                     n_boot: int = 10_000, seed: int = 0, level: float = 0.95, chunk: int = 500,
                     indices: np.ndarray | None = None) -> dict:
    """resample rows, score both models on the same resample, interval for each macro f1 and for a minus b"""
    n = len(y_true)
    if not (n == len(pred_a) == len(pred_b)):
        raise ValueError("y_true, pred_a and pred_b need the same length")
    if n == 0:
        raise ValueError("nothing to resample")
    index = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    t, a, b = _codes(y_true, index), _codes(pred_a, index), _codes(pred_b, index)
    if indices is None:
        indices = bootstrap_indices(n, n_boot, seed)
    n_boot = int(indices.shape[0])
    fa, fb = np.empty(n_boot), np.empty(n_boot)
    for start in range(0, n_boot, chunk):  # chunks keep memory at chunk x n ints
        idx = indices[start:start + chunk]
        fa[start:start + len(idx)] = _resample_macro_f1(t, a, idx, k)
        fb[start:start + len(idx)] = _resample_macro_f1(t, b, idx, k)  # same rows for b, that is what makes it paired
    diff = fa - fb
    everything = np.arange(n)[None, :]  # the test window itself, no resampling
    point_a = float(_resample_macro_f1(t, a, everything, k)[0])
    point_b = float(_resample_macro_f1(t, b, everything, k)[0])

    def block(samples: np.ndarray, point: float) -> dict:
        low, high = percentile_interval(samples, level)
        return {"point": point, "low": low, "high": high, "se": float(samples.std(ddof=1)) if n_boot > 1 else 0.0,
                "boot_mean": float(samples.mean())}

    out = {
        "n": n,
        "n_boot": n_boot,
        "seed": seed,
        "level": level,
        "a": block(fa, point_a),
        "b": block(fb, point_b),
        "diff": block(diff, point_a - point_b),
    }
    out["diff"]["share_a_better"] = float((diff > 0).mean())  # resamples where a has the higher macro f1
    out["diff"]["share_b_better"] = float((diff < 0).mean())
    out["diff"]["share_tied"] = float((diff == 0).mean())
    return out


def check_probabilities(proba: np.ndarray, tol: float = 1e-6) -> None:
    """every row a proper distribution, raises if not"""
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2 or proba.shape[0] == 0:
        raise ValueError(f"need a non empty rows x classes array, got shape {proba.shape}")
    if not np.isfinite(proba).all() or (proba < -tol).any() or (proba > 1 + tol).any():
        raise ValueError("probabilities must be finite and inside 0 to 1")
    worst = float(np.abs(proba.sum(axis=1) - 1.0).max())  # biggest miss from 1 over all rows
    if worst > tol:
        raise ValueError(f"a row sums to 1 +- {worst:.2e}, more than {tol}")


def check_top_k(ranked: Sequence[Sequence[tuple[str, float]]]) -> None:
    """top-k lists highest first with no class twice, raises if not"""
    for i, row in enumerate(ranked):
        probs = [p for _, p in row]
        if any(a < b for a, b in zip(probs, probs[1:])):
            raise ValueError(f"row {i} top-k not sorted high to low: {probs}")
        if len({c for c, _ in row}) != len(row):
            raise ValueError(f"row {i} has a class twice")


def bin_index(confidence: np.ndarray, n_bins: int) -> np.ndarray:
    """equal-width bins (0, 1/b], (1/b, 2/b] ... (1 - 1/b, 1], a value on an edge goes to the lower bin"""
    edges = np.arange(n_bins + 1) / n_bins  # i / b is exact, linspace would give 0.7000000000000001
    idx = np.searchsorted(edges, confidence, side="left") - 1  # edges[i] < c <= edges[i + 1]
    return np.clip(idx, 0, n_bins - 1)  # confidence 0 joins the first bin


def calibration_bins(confidence: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> list[dict]:
    """per bin count, mean confidence and accuracy, empty bins kept with none so the curve shows the gap"""
    conf = np.asarray(confidence, dtype=float)
    hit = np.asarray(correct, dtype=float)
    if conf.shape != hit.shape or conf.ndim != 1:
        raise ValueError("confidence and correct need the same 1d shape")
    if n_bins < 1:
        raise ValueError("need at least one bin")
    if ((conf < 0) | (conf > 1)).any():
        raise ValueError("confidence must be inside 0 to 1")
    idx = bin_index(conf, n_bins)
    count = np.bincount(idx, minlength=n_bins)
    conf_sum = np.bincount(idx, weights=conf, minlength=n_bins)
    hit_sum = np.bincount(idx, weights=hit, minlength=n_bins)
    out = []
    for i in range(n_bins):
        n = int(count[i])
        out.append({
            "low": i / n_bins,
            "high": (i + 1) / n_bins,
            "count": n,
            "mean_confidence": float(conf_sum[i] / n) if n else None,
            "accuracy": float(hit_sum[i] / n) if n else None,
        })
    return out


def expected_calibration_error(confidence: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    """sum over bins of share of rows in the bin times abs(accuracy - mean confidence)"""
    bins = calibration_bins(confidence, correct, n_bins)
    total = sum(b["count"] for b in bins)
    if total == 0:
        raise ValueError("nothing to score")
    return float(sum(b["count"] / total * abs(b["accuracy"] - b["mean_confidence"]) for b in bins if b["count"]))


def max_calibration_error(confidence: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    """worst single bin gap, a small bin can drive it so read it with the counts"""
    bins = calibration_bins(confidence, correct, n_bins)
    return float(max(abs(b["accuracy"] - b["mean_confidence"]) for b in bins if b["count"]))
