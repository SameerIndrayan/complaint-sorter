"""second routing step: one tf-idf issue classifier per product class, scored with the true and the predicted product"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import joblib
import pandas as pd

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.clean import clean_text
from complaint_sorter.evaluate import _safe_div
from complaint_sorter.labels import add_issue_labels
from complaint_sorter.split import WINDOWS, time_split

# small grid picked on the validation window, issues are much more skewed than products so class weighting is a real choice
ISSUE_GRID = [{"alpha": a, "class_weight": w} for w in ("balanced", None) for a in (0.015625, 0.0625, 0.25, 1.0)]


class IssueRouter:
    """one logreg per product class, the product decides which one answers"""

    def __init__(self, alpha: float = 0.25, class_weight: str | None = "balanced", features: str = "word+char",
                 max_features: int = 100_000):
        self.settings = {"classifier": "logreg", "features": features, "alpha": alpha, "class_weight": class_weight,
                         "max_features": max_features}  # logreg because some issues have 1 train row, too few for 3 fold calibration
        self.models: dict[str, TfidfBaseline | str] = {}  # a plain string means the product only ever had one issue
        self.names: dict[str, dict[str, str]] = {}  # product -> issue -> raw cfpb name to show
        self.counts: dict[str, Counter] = {}  # train rows per issue, for the majority baseline

    def fit(self, texts: Sequence[str], products: Sequence[str], issues: Sequence[str],
            raw_names: Sequence[str] | None = None) -> "IssueRouter":
        df = pd.DataFrame({"text": list(texts), "product": list(products), "issue": list(issues),
                           "raw": list(raw_names) if raw_names is not None else list(issues)})
        df = df[df["issue"].notna()]  # dropped issues are not a queue
        for product, part in df.groupby("product"):
            self.counts[product] = Counter(part["issue"])
            self.names[product] = {i: g["raw"].value_counts().index[0] for i, g in part.groupby("issue")}  # most used name in train is the current form
            if part["issue"].nunique() == 1:
                self.models[product] = part["issue"].iloc[0]  # nothing to learn
                continue
            s = self.settings
            self.models[product] = TfidfBaseline(alpha=s["alpha"], max_features=s["max_features"], features=s["features"],
                                                 classifier="logreg", class_weight=s["class_weight"]).fit(
                part["text"].tolist(), part["issue"].tolist())
        return self

    @property
    def products(self) -> list[str]:
        return sorted(self.models)

    def top_k(self, texts: Sequence[str], products: Sequence[str], k: int = 3) -> list[list[tuple[str, float]]]:
        """k most likely issues per text inside the given product, empty list if that product has no model"""
        out: list[list[tuple[str, float]]] = [[] for _ in texts]
        by_product: dict[str, list[int]] = {}
        for i, p in enumerate(products):
            by_product.setdefault(p, []).append(i)  # batch rows per product so each model runs once
        for p, idx in by_product.items():
            m = self.models.get(p)
            if m is None:
                continue  # unknown product, no issue guess
            if isinstance(m, str):
                for i in idx:
                    out[i] = [(m, 1.0)]
                continue
            for i, ranked in zip(idx, m.top_k([texts[i] for i in idx], k=k)):
                out[i] = [(str(c), p) for c, p in ranked]  # plain str, not numpy str, so results dump to json
        return out

    def majority(self, product: str, k: int = 3) -> list[str]:
        """the k issues with most train rows in a product, the no text baseline"""
        return [i for i, _ in self.counts.get(product, Counter()).most_common(k)]

    def display(self, product: str, issue: str) -> str:
        return self.names.get(product, {}).get(issue, issue.replace("_", " ").capitalize())

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "IssueRouter":
        return joblib.load(path)


def issue_scores(router: IssueRouter, texts: Sequence[str], true_products: Sequence[str], true_issues: Sequence[str],
                 route_products: Sequence[str] | None = None) -> dict:
    """top-1 and top-3 issue accuracy, a hit needs the routed product to be the true one and the issue in the top k"""
    route_products = list(true_products) if route_products is None else list(route_products)
    ranked = router.top_k(list(texts), route_products, k=3)
    rows = []
    for tp, ti, rp, r in zip(true_products, true_issues, route_products, ranked, strict=True):
        guesses = [i for i, _ in r] if rp == tp else []  # wrong product means the wrong queue whatever the issue
        common = router.majority(rp, 3) if rp == tp else []  # no text baseline, most common issues of the routed product
        rows.append({"product": tp, "top1": guesses[:1] == [ti], "top3": ti in guesses[:3],
                     "majority_top1": common[:1] == [ti], "majority_top3": ti in common,
                     "product_right": rp == tp})
    df = pd.DataFrame(rows, columns=["product", "top1", "top3", "majority_top1", "majority_top3", "product_right"])
    n = len(df)

    def block(d: pd.DataFrame) -> dict:
        return {"n": int(len(d)), "top1_accuracy": _safe_div(d["top1"].sum(), len(d)),
                "top3_accuracy": _safe_div(d["top3"].sum(), len(d)),
                "product_accuracy": _safe_div(d["product_right"].sum(), len(d)),
                "top1_given_product_right": _safe_div(d["top1"].sum(), d["product_right"].sum())}  # issue step alone on rows the product step got right

    out = block(df)
    out["majority_top1_accuracy"] = _safe_div(df["majority_top1"].sum(), n)
    out["majority_top3_accuracy"] = _safe_div(df["majority_top3"].sum(), n)
    out["per_product"] = {p: {**block(g), "majority_top1_accuracy": _safe_div(g["majority_top1"].sum(), len(g))}
                          for p, g in df.groupby("product")}
    return out


def evaluate_router(router: IssueRouter, part: pd.DataFrame, product_model: TfidfBaseline | None = None) -> dict:
    """score one window with the true product and, if a product model is given, with its prediction"""
    part = part[part["issue_class"].notna()]
    texts = part["text"].tolist()
    out = {"true_product": issue_scores(router, texts, part["product_class"].tolist(), part["issue_class"].tolist())}
    if product_model is not None:
        predicted = list(product_model.predict(texts))
        out["predicted_product"] = issue_scores(router, texts, part["product_class"].tolist(),
                                                part["issue_class"].tolist(), predicted)
    seen = {(p, i) for p, c in router.counts.items() for i in c}
    out["unseen_issue_rows"] = int(sum((p, i) not in seen for p, i in zip(part["product_class"], part["issue_class"])))  # can never be right
    return out


def fit_router(train: pd.DataFrame, **settings) -> IssueRouter:
    return IssueRouter(**settings).fit(train["text"].tolist(), train["product_class"].tolist(),
                                       train["issue_class"].tolist(), train["issue"].tolist())


def train_and_evaluate_issues(df: pd.DataFrame, product_model: TfidfBaseline | None = None, mode: str = "mask",
                              grid: Sequence[dict] = ISSUE_GRID, max_features: int = 100_000) -> tuple[IssueRouter, dict]:
    """pick the setting on val with the true product, keep that router, then score val and test once"""
    df = add_issue_labels(df) if "issue_class" not in df else df
    df = df.assign(text=[clean_text(t, mode) for t in df["narrative"]])
    parts = time_split(df, WINDOWS)
    train = parts["train"]
    tried, best, best_router = [], None, None
    for setting in grid:
        t0 = time.perf_counter()
        router = fit_router(train, max_features=max_features, **setting)
        seconds = time.perf_counter() - t0
        val = evaluate_router(router, parts["val"])["true_product"]
        tried.append({**setting, "val_top1_accuracy": val["top1_accuracy"], "val_top3_accuracy": val["top3_accuracy"],
                      "train_seconds": seconds})
        if best is None or val["top1_accuracy"] > best["val_top1_accuracy"]:  # first one wins a tie
            best, best_router = tried[-1], router
    result = {
        "model": "tfidf_logreg_per_product",
        "target": "issue_class within product_class",
        "redaction_mode": mode,
        "selection": "val top-1 issue accuracy with the true product",
        "grid": tried,
        "chosen": {"alpha": best["alpha"], "class_weight": best["class_weight"], "features": "word+char",
                   "max_features": max_features},
        "train_rows": int(train["issue_class"].notna().sum()),
        "issues_per_product": {p: len(c) for p, c in best_router.counts.items()},
        "product_model": product_model.settings if product_model is not None else None,
    }
    for name in ("val", "test"):
        result[name] = evaluate_router(best_router, parts[name], product_model)
    return best_router, result


def format_issue_table(result: dict, window: str = "test") -> str:
    """markdown table of issue accuracy per product, true product vs predicted product"""
    w = result[window]
    lines = ["| product | n | top-1 true product | top-3 true product | top-1 predicted product | top-3 predicted product | majority top-1 |",
             "|---|---|---|---|---|---|---|"]
    t, p = w["true_product"], w.get("predicted_product")
    for prod, r in t["per_product"].items():
        q = p["per_product"][prod] if p else None
        lines.append(f"| {prod} | {r['n']} | {r['top1_accuracy']:.3f} | {r['top3_accuracy']:.3f} | "
                     f"{q['top1_accuracy'] if q else float('nan'):.3f} | {q['top3_accuracy'] if q else float('nan'):.3f} | "
                     f"{r['majority_top1_accuracy']:.3f} |")
    lines.append(f"| all | {t['n']} | {t['top1_accuracy']:.3f} | {t['top3_accuracy']:.3f} | "
                 f"{p['top1_accuracy'] if p else float('nan'):.3f} | {p['top3_accuracy'] if p else float('nan'):.3f} | "
                 f"{t['majority_top1_accuracy']:.3f} |")
    return "\n".join(lines)
