"""pick the baseline setting on the validation window only, the test window is never loaded here"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from complaint_sorter.baseline import CLASSIFIERS, FEATURE_SETS, build_classifier, build_features
from complaint_sorter.clean import clean_text
from complaint_sorter.evaluate import summarize, top_k_accuracy
from complaint_sorter.labels import CLASSES
from complaint_sorter.split import WINDOWS, describe, time_split

DEFAULT_OUT = "docs/results/tuning.json"
TUNING_WINDOWS = tuple(w for w in WINDOWS if w.name in ("train", "val"))  # test is left out so its rows are dropped at the split

ALPHAS = {
    "logreg": (0.0625, 0.125, 0.25, 0.5, 1.0),  # 0.25 is the old fixed setting, C runs 16 down to 1
    "svm_calibrated": (0.5, 1.0, 2.0, 4.0, 8.0),  # C runs 2 down to 0.125, svm likes stronger penalty than logreg
}


def default_grid() -> list[dict]:
    """every classifier x feature set x alpha, in a fixed order so ties are stable"""
    return [
        {"classifier": c, "features": f, "alpha": a}
        for c, f in product(CLASSIFIERS, FEATURE_SETS)
        for a in ALPHAS[c]
    ]


def pick_best(rows: list[dict]) -> dict:
    """highest validation macro f1, the first one in grid order wins a tie"""
    best = rows[0]
    for r in rows[1:]:
        if r["val_macro_f1"] > best["val_macro_f1"]:  # strict so earlier rows keep ties
            best = r
    return best


def tune(df: pd.DataFrame, mode: str = "mask", grid: list[dict] | None = None, max_features: int = 100_000,
         labels: list[str] | tuple[str, ...] = CLASSES) -> dict:
    """fit every setting on train, score on val, return all rows and the winner"""
    grid = default_grid() if grid is None else grid
    parts = time_split(df, TUNING_WINDOWS)  # only train and val come back
    train, val = parts["train"], parts["val"]
    x_train_text = [clean_text(t, mode) for t in train["narrative"]]
    x_val_text = [clean_text(t, mode) for t in val["narrative"]]
    y_train, y_val = train["product_class"].tolist(), val["product_class"].tolist()

    rows = []
    for features in dict.fromkeys(g["features"] for g in grid):  # unique feature sets in grid order
        t0 = time.perf_counter()
        vec = build_features(features, max_features).fit(x_train_text)  # vocab and idf from train only
        x_train, x_val = vec.transform(x_train_text), vec.transform(x_val_text)
        vec_seconds = time.perf_counter() - t0
        for g in (g for g in grid if g["features"] == features):
            clf = build_classifier(g["classifier"], g["alpha"])
            t0 = time.perf_counter()
            clf.fit(x_train, y_train)
            fit_seconds = time.perf_counter() - t0
            proba = clf.predict_proba(x_val)
            order = np.argsort(-proba, axis=1)[:, :3]  # same top-3 rule as TfidfBaseline.top_k
            ranked = [[clf.classes_[j] for j in idx] for idx in order]
            s = summarize(y_val, [r[0] for r in ranked], labels)
            rows.append({
                **g,
                "val_macro_f1": s["macro_f1"],
                "val_accuracy": s["accuracy"],
                "val_top3_accuracy": top_k_accuracy(y_val, ranked, 3),
                "fit_seconds": fit_seconds,
                "vectorize_seconds": vec_seconds,  # shared by every row with these features
            })
            print(f"{g['classifier']:15s} {features:10s} alpha {g['alpha']:<7g} val macro f1 {s['macro_f1']:.4f}")

    best = pick_best(rows)
    return {
        "target": "product_class",
        "redaction_mode": mode,
        "max_features": max_features,
        "selected_by": "validation macro f1",
        "windows_used": [w.name for w in TUNING_WINDOWS],
        "split": describe(parts),
        "settings": rows,
        "best": {k: best[k] for k in ("classifier", "features", "alpha")},
        "best_val_macro_f1": best["val_macro_f1"],
    }


def load_best(path: str | Path = DEFAULT_OUT) -> dict | None:
    """chosen setting from a saved tuning run, none if there is no file"""
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text())["best"]


def main(argv: list[str] | None = None) -> None:
    from complaint_sorter.run import DEFAULT_DATA, load_extract  # late import, run imports this module too

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--mode", default="mask", choices=["keep", "mask", "drop"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    result = tune(load_extract(args.data), args.mode)
    result["data"] = args.data
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    b = result["best"]
    print(f"best {b['classifier']} {b['features']} alpha {b['alpha']:g} val macro f1 {result['best_val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
