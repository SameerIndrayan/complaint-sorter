"""pull the real misclassified test complaints, tag candidate causes with simple rules and count the hand labelled causes"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from complaint_sorter.bench import MODELS, load_model
from complaint_sorter.clean import clean_text, normalise, redaction_share
from complaint_sorter.labels import CLASSES, ISSUE_MAP
from complaint_sorter.run import DEFAULT_DATA, load_extract
from complaint_sorter.split import time_split

DEFAULT_OUT = "docs/results/errors.json"
DEFAULT_LABELS = "docs/results/error_sample.csv"
SAMPLE_SIZE = 100
SAMPLE_SEED = 0
HEAVY_REDACTION = 0.10  # 1 token in 10 is a placeholder, about the top tenth of the train window
TAGS = ("taxonomy_drift", "heavy_redaction", "multi_product", "near_duplicate_issue")
BASE_TAGS = ("taxonomy_drift", "heavy_redaction", "two_class_terms", "issue_in_other_class")  # same ideas without the prediction so right rows can carry them too

# hand labelled cause groups, one per sampled error, the main reason after reading the whole narrative
CAUSES = {
    "both_products": "the narrative is about both the true and the predicted product, either queue is defensible",
    "shared_issue": "a credit report issue filed under a lender product, the text reads like the predicted queue",
    "filed_elsewhere": "the narrative is mainly about the predicted product, the consumer picked another product on the form",
    "third_product": "the narrative is mainly about a product that is neither the true nor the predicted one",
    "redaction": "the words that name the product, app or card are XXXX, so the text alone cannot tell",
    "vague": "too short or too general to tell the product, or a legal template with no product in it",
    "model_miss": "the product is clear from the text, sometimes only from a named lender, and the model still got it wrong",
}

# words that point hard at one product, hand picked, matched as whole words on lowercased text
STRONG_TERMS: dict[str, tuple[str, ...]] = {
    "credit_reporting": ("credit report", "credit reports", "credit reporting", "credit bureau", "credit bureaus",
                         "equifax", "experian", "transunion", "trans union", "fcra", "credit file", "hard inquiry",
                         "hard inquiries", "consumer reporting agency"),
    "debt_collection": ("debt collector", "debt collectors", "collection agency", "collections agency",
                        "collection agencies", "fdcpa", "validation of the debt", "debt validation", "validate the debt",
                        "collection account", "in collections"),
    "credit_card": ("credit card", "credit cards", "credit limit", "annual fee", "cash advance", "balance transfer"),
    "prepaid_card": ("prepaid", "gift card", "gift cards", "netspend", "green dot", "payroll card", "direct express",
                     "ebt"),
    "checking_savings": ("checking account", "savings account", "overdraft", "overdrafts", "debit card", "atm", "nsf"),
    "mortgage": ("mortgage", "escrow", "foreclosure", "loan modification", "refinance", "home loan"),
    "student_loan": ("student loan", "student loans", "navient", "nelnet", "mohela", "fedloan", "aidvantage", "pslf",
                     "public service loan forgiveness", "income driven repayment"),
    "vehicle_loan": ("car loan", "auto loan", "vehicle", "repossess", "repossessed", "repossession", "dealership",
                     "car payment"),
    "personal_loan": ("payday", "personal loan", "title loan", "installment loan"),
    "money_transfer": ("zelle", "venmo", "paypal", "cash app", "western union", "moneygram", "wire transfer",
                       "coinbase", "crypto", "bitcoin", "money transfer"),
}
_TERM_RE = {c: re.compile(r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b") for c, terms in STRONG_TERMS.items()}


def strong_classes(text: str) -> set[str]:
    """every class with at least one strong term in the text"""
    low = normalise(text).lower()
    return {c for c, rx in _TERM_RE.items() if rx.search(low)}


def taxonomy_drift(raw_product: str, seen_products: Iterable[str]) -> bool:
    """raw cfpb product name never seen in the train window, the label map has to carry it"""
    return raw_product not in set(seen_products)


def heavy_redaction(text: str, threshold: float = HEAVY_REDACTION) -> bool:
    """share of XXXX style tokens at or above the threshold"""
    return redaction_share(text) >= threshold


def multi_product(text: str, true_class: str, predicted: str) -> bool:
    """strong terms from both the true and the predicted class appear in the narrative"""
    found = strong_classes(text)
    return true_class != predicted and true_class in found and predicted in found


def near_duplicate_issue(raw_issue: str, true_class: str, predicted: str) -> bool:
    """the raw issue name the consumer picked also exists under the predicted product, like a credit report dispute filed under a card"""
    return true_class != predicted and raw_issue in ISSUE_MAP.get(predicted, {})


def two_class_terms(text: str) -> bool:
    """strong terms from at least two classes, whatever the model said"""
    return len(strong_classes(text)) >= 2


def issue_in_other_class(raw_issue: str, true_class: str) -> bool:
    """the raw issue name also exists under some other product class"""
    return any(raw_issue in m for c, m in ISSUE_MAP.items() if c != true_class)


def tag_row(text: str, raw_product: str, raw_issue: str, true_class: str, predicted: str,
            seen_products: Iterable[str], threshold: float = HEAVY_REDACTION) -> dict[str, bool]:
    """all four rule tags for one complaint"""
    return {
        "taxonomy_drift": taxonomy_drift(raw_product, seen_products),
        "heavy_redaction": heavy_redaction(text, threshold),
        "multi_product": multi_product(text, true_class, predicted),
        "near_duplicate_issue": near_duplicate_issue(raw_issue, true_class, predicted),
        "two_class_terms": two_class_terms(text),
        "issue_in_other_class": issue_in_other_class(raw_issue, true_class),
    }


def tag_frame(test: pd.DataFrame, predicted: Sequence[str], confidence: Sequence[float],
              seen_products: Iterable[str], threshold: float = HEAVY_REDACTION) -> pd.DataFrame:
    """one row per test complaint with the prediction, whether it was right and the rule tags"""
    seen = set(seen_products)
    rows = []
    for r, pred, conf in zip(test.itertuples(index=False), predicted, confidence):
        tags = tag_row(r.narrative, r.product, r.issue, r.product_class, pred, seen, threshold)
        rows.append({"complaint_id": int(r.complaint_id), "date_received": str(r.date_received)[:10],
                     "product": r.product, "issue": r.issue, "true_class": r.product_class,
                     "predicted": str(pred), "confidence": round(float(conf), 4), "correct": r.product_class == pred,
                     "redaction_share": round(redaction_share(r.narrative), 4), "words": len(normalise(r.narrative).split()),
                     **tags})
    return pd.DataFrame(rows)


def tag_rates(tagged: pd.DataFrame) -> dict:
    """how many errors each rule tags, and for the prediction free tags the error rate with and without them"""
    err, ok = tagged[~tagged["correct"]], tagged[tagged["correct"]]
    out = {"errors": int(len(err)), "correct": int(len(ok)), "tags": {}, "base_tags": {}}
    for t in TAGS:
        out["tags"][t] = {"errors_tagged": int(err[t].sum()), "share_of_errors": float(err[t].mean()) if len(err) else 0.0}
    for t in BASE_TAGS:
        on, off = tagged[tagged[t]], tagged[~tagged[t]]
        out["base_tags"][t] = {"rows": int(len(on)), "share_of_errors": float(err[t].mean()) if len(err) else 0.0,
                               "share_of_correct": float(ok[t].mean()) if len(ok) else 0.0,
                               "error_rate_when_tagged": float((~on["correct"]).mean()) if len(on) else None,  # a tag only points at a cause if this beats the next one
                               "error_rate_when_not": float((~off["correct"]).mean()) if len(off) else None}
    out["errors_with_no_tag"] = int((~err[list(TAGS)].any(axis=1)).sum())
    out["errors_with_no_tag_except_drift"] = int((~err[[t for t in TAGS if t != "taxonomy_drift"]].any(axis=1)).sum())  # drift fires on whole renamed products
    return out


def draw_sample(errors: pd.DataFrame, n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> pd.DataFrame:
    """random errors to label by hand, sorted by id so the csv is easy to diff"""
    if len(errors) < n:
        raise ValueError(f"only {len(errors)} errors, cannot sample {n}")
    return errors.sample(n=n, random_state=seed).sort_values("complaint_id").reset_index(drop=True)


def read_labels(path: str | Path) -> pd.DataFrame:
    """the hand labelled csv, every cause must be one of CAUSES and ids must be unique"""
    df = pd.read_csv(path, dtype={"complaint_id": "int64"}, keep_default_na=False)
    if df["complaint_id"].duplicated().any():
        raise ValueError("a complaint id is labelled twice")
    bad = sorted(set(df["cause"]) - set(CAUSES) - {""})  # empty means not labelled yet
    if bad:
        raise ValueError(f"unknown or empty cause {bad}, pick from {sorted(CAUSES)}")
    return df


def cause_shares(causes: Sequence[str]) -> dict[str, dict]:
    """count and share of each cause group, every group listed even at 0"""
    n = len(causes)
    if n == 0:
        raise ValueError("no labels")
    counts = {c: 0 for c in CAUSES}
    for c in causes:
        if c not in counts:
            raise ValueError(f"unknown cause {c!r}")
        counts[c] += 1
    return {c: {"count": k, "share": k / n} for c, k in counts.items()}


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 percent interval for a share k of n, stays inside 0 to 1 even at 0 or n"""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k} n={n}")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def cause_vs_tags(labelled: pd.DataFrame) -> dict[str, dict[str, int]]:
    """for each hand cause, how many of its rows each rule tagged, shows which rules line up with which causes"""
    out = {}
    for c in CAUSES:
        rows = labelled[labelled["cause"] == c]
        out[c] = {"rows": int(len(rows)), **{t: int(rows[t].sum()) for t in TAGS}}
    return out


def summarise_labels(labelled: pd.DataFrame) -> dict:
    """cause shares with intervals, the rule tag cross table and the most common swaps in the sample"""
    shares = cause_shares(labelled["cause"].tolist())
    n = len(labelled)
    for c, s in shares.items():
        lo, hi = wilson_interval(s["count"], n)
        s["ci95"] = [lo, hi]
    for c, s in shares.items():
        conf = labelled.loc[labelled["cause"] == c, "confidence"]
        s["median_confidence"] = float(conf.median()) if len(conf) else None  # how sure the model was on these errors
    swaps = labelled.groupby(["true_class", "predicted"]).size().sort_values(ascending=False, kind="stable")
    top = []
    for (t, p), k in swaps.head(5).items():
        rows = labelled[(labelled["true_class"] == t) & (labelled["predicted"] == p)]
        top.append({"true": t, "predicted": p, "count": int(k),
                    "causes": {c: int(v) for c, v in rows["cause"].value_counts().items()}})  # why this swap happens
    return {"n": n, "causes": shares, "cause_vs_tags": cause_vs_tags(labelled), "top_swaps": top}


def predict(model, run: dict, test: pd.DataFrame) -> tuple[list[str], list[float]]:
    """top class and its probability for each test complaint, cleaned the way the model was trained"""
    texts = [clean_text(t, run["redaction_mode"]) for t in test["narrative"]]
    top = model.top_k(texts, k=1)
    return [str(r[0][0]) for r in top], [float(r[0][1]) for r in top]


def label_template(sample: pd.DataFrame, other: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """the csv to fill in by hand, cause and note start empty"""
    cols = ["complaint_id", "date_received", "product", "issue", "true_class", "predicted", "confidence", *TAGS]  # tags are a copy for reading, the summary recomputes them
    out = sample[cols].copy()
    for name, preds in (other or {}).items():
        out[f"{name}_predicted"] = preds  # what the other model said on the same complaint
    out["cause"] = ""
    out["note"] = ""
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--models", default="tfidf,bert", help="comma list, the first one is sampled, tfidf only skips torch")
    ap.add_argument("--model", help="saved tf-idf model, default artifacts/baseline.joblib")
    ap.add_argument("--results", help="tf-idf run json, default docs/results/baseline_product.json")
    ap.add_argument("--bert-model", help="saved bert folder, default artifacts/bert_product")
    ap.add_argument("--bert-results", help="bert run json, default docs/results/bert_product.json")
    ap.add_argument("--labels", default=DEFAULT_LABELS, help="hand labelled sample csv")
    ap.add_argument("--write-template", action="store_true", help="write an empty label csv for the sample, never overwrites")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    paths = {"tfidf": (args.model, args.results), "bert": (args.bert_model, args.bert_results)}
    names = [n.strip() for n in args.models.split(",") if n.strip()]
    parts = time_split(load_extract(args.data))
    test = parts["test"]
    seen = set(parts["train"]["product"])
    tagged, out = {}, {"window": "test", "n": int(len(test)), "heavy_redaction_threshold": HEAVY_REDACTION,
                       "seen_products_in_train": sorted(seen), "models": {}}
    for name in names:
        if name not in paths:
            raise SystemExit(f"unknown model {name}, pick from {sorted(MODELS)}")
        model_path = paths[name][0] or MODELS[name]["model"]
        run_path = paths[name][1] or MODELS[name]["results"]
        if not Path(model_path).exists():
            raise SystemExit(f"no {name} model at {model_path}, train it first")
        run = json.loads(Path(run_path).read_text())
        pred, conf = predict(load_model(name, model_path), run, test)
        t = tag_frame(test, pred, conf, seen)
        acc = float(t["correct"].mean())
        if abs(acc - run["test"]["accuracy"]) > 1e-9:
            raise SystemExit(f"{name} accuracy {acc:.4f} does not match {run_path}, rerun the model first")  # same model as the tables
        tagged[name] = t
        out["models"][name] = {"results": run_path, **tag_rates(t)}
        print(f"{name}: {out['models'][name]['errors']} errors of {len(t)}")
        for tag, s in out["models"][name]["tags"].items():
            print(f"  {tag}: {s['errors_tagged']} errors ({s['share_of_errors']:.1%})")
        for tag, s in out["models"][name]["base_tags"].items():
            print(f"  {tag}: {s['rows']} rows, error rate {s['error_rate_when_tagged']:.1%} with vs {s['error_rate_when_not']:.1%} without")

    if len(names) > 1:
        a, b = names[0], names[1]
        wrong_a, wrong_b = ~tagged[a]["correct"], ~tagged[b]["correct"]
        out["overlap"] = {"both_wrong": int((wrong_a & wrong_b).sum()), f"only_{a}_wrong": int((wrong_a & ~wrong_b).sum()),
                          f"only_{b}_wrong": int((~wrong_a & wrong_b).sum()),
                          "both_wrong_same_class": int((wrong_a & wrong_b & (tagged[a]["predicted"] == tagged[b]["predicted"])).sum())}

    first = names[0]
    errors = tagged[first][~tagged[first]["correct"]]
    sample = draw_sample(errors)
    labels_path = Path(args.labels)
    if args.write_template:
        if labels_path.exists():
            raise SystemExit(f"{labels_path} exists, not overwriting hand labels")
        others = {n: tagged[n].set_index("complaint_id").loc[sample["complaint_id"], "predicted"].tolist() for n in names[1:]}
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        label_template(sample, others).to_csv(labels_path, index=False)
        print(f"wrote {labels_path}, fill in cause and note by hand")
    if labels_path.exists():
        hand = read_labels(labels_path)
        if sorted(hand["complaint_id"]) != sorted(sample["complaint_id"]):
            print(f"{labels_path} is not the current sample of {first} errors, the model or data changed, skipping the hand labels")  # warn only so a retrain on another machine still runs
        elif (hand["cause"] == "").any():
            print(f"{(hand['cause'] == '').sum()} rows still unlabelled in {labels_path}")
        else:
            labelled = sample.merge(hand[["complaint_id", "cause"]], on="complaint_id")  # tags come from the code, not the csv
            for n in names[1:]:
                labelled[f"{n}_correct"] = tagged[n].set_index("complaint_id").loc[labelled["complaint_id"], "correct"].to_numpy()
            summary = summarise_labels(labelled)
            summary.update({"model": first, "labels": str(labels_path), "seed": SAMPLE_SEED, "drawn_from_errors": int(len(errors))})
            for n in names[1:]:
                summary[f"{n}_right_on_sample"] = {c: int(labelled.loc[labelled["cause"] == c, f"{n}_correct"].sum()) for c in CAUSES}
            out["hand_labels"] = summary
            print(f"hand labels, {summary['n']} {first} errors:")
            for c, s in summary["causes"].items():
                print(f"  {c}: {s['count']} ({s['share']:.0%}, 95% {s['ci95'][0]:.0%} to {s['ci95'][1]:.0%})")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
