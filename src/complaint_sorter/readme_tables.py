"""write the readme results tables between marker comments from docs/results, nothing is trained or loaded"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import mean

from complaint_sorter.markdown import f3, pct, signed, table

DEFAULT_README = "README.md"
DEFAULT_RESULTS_DIR = "docs/results"
MARKER = re.compile(r"<!-- results:([a-z0-9_]+) -->\n(.*?)<!-- /results:\1 -->", re.S)  # start tag, anything, the matching end tag
OPEN = re.compile(r"<!-- results:([a-z0-9_]+) -->")  # used to catch a start tag with no end
TFIDF, BERT = "tuned TF-IDF SVM", "small BERT"
PRE_TUNING = {"classifier": "logreg", "features": "word+char", "alpha": 0.25}  # the fixed setting run.py trained before tune.py existed
CLASSIFIERS = {"logreg": "logistic regression", "svm_calibrated": "linear SVM, calibrated"}
CLASS_WORDS = {"checking_savings": "checking or savings"}  # every other class reads fine with the underscore turned into a space
RULES = [  # rule tag on errors, the same idea without the prediction for the base rate, row label
    ("taxonomy_drift", "taxonomy_drift", "taxonomy drift"),
    ("heavy_redaction", "heavy_redaction", "heavy redaction"),
    ("multi_product", "two_class_terms", "multi product / strong terms from two classes"),
    ("near_duplicate_issue", "issue_in_other_class", "near duplicate issue / issue name under another product"),
]
CAUSE_TEXT = {  # short readme wording of errors.CAUSES, same keys
    "filed_elsewhere": "filed elsewhere: the text is about the predicted product, the consumer picked another one",
    "vague": "vague: too short, too general, or a legal template with no product in it",
    "both_products": "both products: the text is about the true and the predicted product, either queue fits",
    "model_miss": "model miss: the product is clear from the text",
    "redaction": "redaction: the word that names the product, app or card is `XXXX`",
    "third_product": "third product: the text is about a product that is neither the true nor the predicted one",
    "shared_issue": "shared issue: a credit report issue filed under a lender product",
}
MODES = {
    "keep": "keep (`XXXX` left as a word)",
    "mask": "mask (`_redacted_`, `_date_`, `_amount_`, the default)",
    "drop": "drop (placeholders removed)",
}


class Results:
    """reads each results json once, stops with the missing file named"""

    def __init__(self, results_dir: str | Path):
        self.dir = Path(results_dir)
        self.cache: dict[str, dict] = {}

    def __getitem__(self, name: str) -> dict:
        if name not in self.cache:
            path = self.dir / f"{name}.json"
            if not path.exists():
                raise SystemExit(f"no {path}, run the step that writes it first")
            self.cache[name] = json.loads(path.read_text())
        return self.cache[name]


def better(a: float, b: float, fmt, higher: bool = True) -> list[str]:
    """both cells formatted, the better one in bold, no bold when they print the same"""
    sa, sb = fmt(a), fmt(b)
    if sa == sb:
        return [sa, sb]
    a_wins = a > b if higher else a < b
    return [f"**{sa}**", sb] if a_wins else [sa, f"**{sb}**"]


def secs(x: float) -> str:
    return f"{x:.1f} s"


def per_sec(x: float) -> str:
    return f"{x:,.0f} complaints/s"


def latency(lat: dict) -> str:
    return f"{lat['p50_ms']:.2f} ms / {lat['p95_ms']:.2f} ms"


def class_words(name: str) -> str:
    return CLASS_WORDS.get(name, name.replace("_", " "))


def share_of(count: int, total: int) -> str:
    """count of total with the percent, the way the confusion swaps are read out"""
    return f"{count} of {total} ({pct(count / total)})"


def per_class_rows(per_class: list[dict]) -> list[list[str]]:
    return [[p["class"], f3(p["precision"]), f3(p["recall"]), f3(p["f1"]), f"{p['support']:,}"] for p in per_class]


def tuning(r: Results) -> str:
    """best alpha and its val macro f1 for each classifier and feature set, overall best in bold"""
    settings = r["tuning"]["settings"]
    top = max(s["val_macro_f1"] for s in settings)
    rows = []
    for clf in CLASSIFIERS:
        for feats in ("word", "word+char"):
            group = sorted((s for s in settings if s["classifier"] == clf and s["features"] == feats), key=lambda s: s["alpha"])
            if not group:
                continue
            best = max(group, key=lambda s: s["val_macro_f1"])  # max keeps the first, so the smaller alpha wins an exact tie
            score = f3(best["val_macro_f1"])
            rows.append([CLASSIFIERS[clf], feats, ", ".join(f"{s['alpha']:g}" for s in group), f"{best['alpha']:g}",
                         f"**{score}**" if best["val_macro_f1"] == top else score])
    return table(["classifier", "features", "alpha values tried", "best alpha", "val macro F1 at best"], rows)


def tuned_vs_before(r: Results) -> str:
    """the tuned model next to the fixed setting it replaced, both timed by bench.py"""
    t, b = r["baseline_product"], r["bench"]["models"]["tfidf"]
    old = r["pre_tuning_bench"]
    old_val = [s for s in r["tuning"]["settings"] if all(s[k] == v for k, v in PRE_TUNING.items())][0]  # the old setting is one row of the grid
    rows = [
        ["macro F1", f3(t["test"]["macro_f1"]), f3(old["test_macro_f1"])],
        ["accuracy", f3(t["test"]["accuracy"]), f3(old["test_accuracy"])],
        ["top-3 accuracy", f3(t["test"]["top3_accuracy"]), f3(old["test_top3_accuracy"])],
        ["validation window macro F1", f3(t["val"]["macro_f1"]), f3(old_val["val_macro_f1"])],
        ["training time", secs(t["train_seconds"]), secs(old["train_seconds"])],
        ["latency, one complaint at a time, p50 / p95", latency(b["single_latency"]), latency(old["single_latency"])],
        ["batch throughput", per_sec(b["batch_per_second"]), per_sec(old["batch_per_second"])],
    ]
    head = f"before tuning: {CLASSIFIERS[PRE_TUNING['classifier']].split(',')[0]}, alpha {PRE_TUNING['alpha']:g}"
    return table(["metric (test window)", "tuned: calibrated linear SVM", head], rows)


def tfidf_per_class(r: Results) -> str:
    return table(["class", "precision", "recall", "F1", "support"], per_class_rows(r["baseline_product"]["test"]["per_class"]))


def swaps(r: Results) -> str:
    """the top swaps of either model, each read off both confusion matrices"""
    conf = r["confusion"]["models"]
    pairs = []
    for m in ("tfidf", "bert"):
        for s in conf[m]["top_swaps"]:
            if (s["true"], s["predicted"]) not in pairs:
                pairs.append((s["true"], s["predicted"]))  # tf-idf order first, then the ones only bert has
    runs = [r["baseline_product"]["test"], r["bert_product"]["test"]]
    rows = []
    for true, pred in pairs:
        cells = [f"{class_words(true)} called {class_words(pred)}"]
        for run in runs:
            i, j = run["labels"].index(true), run["labels"].index(pred)
            cells.append(share_of(run["confusion"][i][j], sum(run["confusion"][i])))
        rows.append(cells)
    return table(["biggest swaps, test window", TFIDF, BERT], rows)


def rule_tags(r: Results) -> str:
    """errors each rule tags and the error rate with and without the base rate version of it"""
    m = r["errors"]["models"]["tfidf"]
    rows = []
    for k, (tag, base, label) in enumerate(RULES):
        b = m["base_tags"][base]
        rows.append([f"{label} ({b['rows']:,}{' complaints' if k == 0 else ''})", str(m["tags"][tag]["errors_tagged"]),
                     pct(b["error_rate_when_tagged"]), pct(b["error_rate_when_not"])])
    return table(["rule, TF-IDF, test window", f"errors tagged (of {m['errors']:,})", "error rate with the tag", "error rate without"], rows)


def hand_labels(r: Results) -> str:
    """hand labelled cause groups, biggest first, wilson intervals from errors.py"""
    hand = r["errors"]["hand_labels"]
    right = hand.get("bert_right_on_sample", {})
    rows = []
    for c, s in sorted(hand["causes"].items(), key=lambda kv: -kv[1]["count"]):  # stable sort, ties stay in json order
        conf = f"{s['median_confidence']:.2f}" if s["median_confidence"] is not None else ""
        rows.append([CAUSE_TEXT[c], str(s["count"]), f"{pct(s['ci95'][0], 0)} to {pct(s['ci95'][1], 0)}", conf, str(right.get(c, ""))])
    return table(["cause (hand label)", "errors", "95% interval", "median TF-IDF confidence", "BERT right on these"], rows)


def bert_vs_tfidf(r: Results) -> str:
    """headline metrics of both product models, better one in bold"""
    t, b = r["baseline_product"], r["bert_product"]
    rows = [[name, *better(t[w][k], b[w][k], f3)] for name, w, k in (
        ("macro F1", "test", "macro_f1"), ("accuracy", "test", "accuracy"), ("top-3 accuracy", "test", "top3_accuracy"),
        ("weighted F1", "test", "weighted_f1"), ("validation window macro F1", "val", "macro_f1"))]
    rows.append(["training time", *better(t["train_seconds"], b["train_seconds"], secs, higher=False)])
    rows.append([f"scoring the {b['test']['n']:,} test complaints", "", secs(b["test"]["predict_seconds"])])  # run.py does not time tf-idf scoring, bench.py does below
    return table(["metric (test window)", TFIDF, BERT], rows)


def bert_per_class(r: Results) -> str:
    """bert precision recall f1 per class next to the tf-idf f1"""
    t = {p["class"]: p for p in r["baseline_product"]["test"]["per_class"]}
    rows = [[p["class"], f3(t[p["class"]]["f1"]), f3(p["precision"]), f3(p["recall"]), f3(p["f1"]), signed(p["f1"] - t[p["class"]]["f1"])]
            for p in r["bert_product"]["test"]["per_class"]]
    return table(["class", "TF-IDF F1", "BERT precision", "BERT recall", "BERT F1", "BERT minus TF-IDF"], rows)


def bootstrap(r: Results) -> str:
    """point, percentile interval and sd of each macro f1 and of the gap, 4 decimals"""
    b = r["bootstrap"]["bootstrap"]
    f4 = lambda x: f"{x:.4f}"
    s4 = lambda x: signed(x, 4)
    rows = [[TFIDF, f4(b["a"]["point"]), f"{f4(b['a']['low'])} to {f4(b['a']['high'])}", f4(b["a"]["se"])],
            [BERT, f4(b["b"]["point"]), f"{f4(b['b']['low'])} to {f4(b['b']['high'])}", f4(b["b"]["se"])],
            ["TF-IDF minus BERT", s4(b["diff"]["point"]), f"{s4(b['diff']['low'])} to {s4(b['diff']['high'])}", f4(b["diff"]["se"])]]
    return table(["test window macro F1", "point", f"{b['level'] * 100:.0f} percent interval", "bootstrap sd"], rows)


def calibration(r: Results) -> str:
    """ece at several bin counts, mce, brier and log loss of both models"""
    t, b = r["calibration"]["models"]["tfidf"], r["calibration"]["models"]["bert"]
    eces = lambda c: " / ".join(f"{c['ece'][k]:.4f}" for k in ("5", "15", "20"))
    rows = [["accuracy", f3(t["accuracy"]), f3(b["accuracy"])],
            ["mean top class confidence", f3(t["mean_confidence"]), f3(b["mean_confidence"])],
            ["ECE, 10 bins", f"{t['ece']['10']:.4f}", f"{b['ece']['10']:.4f}"],
            ["ECE, 5 / 15 / 20 bins", eces(t), eces(b)],
            ["worst bin gap (MCE), 10 bins", f3(t["mce_10"]), f3(b["mce_10"])],
            ["Brier score", f"{t['brier']:.4f}", f"{b['brier']:.4f}"],
            ["log loss", f"{t['log_loss']:.4f}", f"{b['log_loss']:.4f}"]]
    return table(["test window", TFIDF, BERT], rows)


def cost(r: Results) -> str:
    """bench.py on the default torch threads, better one in bold, batch time is test rows over throughput"""
    bench = r["bench"]
    t, b = bench["models"]["tfidf"], bench["models"]["bert"]
    n = bench["test_rows"]
    rows = [[name, *better(t[k], b[k], f3)] for name, k in
            (("macro F1", "test_macro_f1"), ("accuracy", "test_accuracy"), ("top-3 accuracy", "test_top3_accuracy"))]
    rows.append(["training time", *better(t["train_seconds"], b["train_seconds"], secs, higher=False)])
    rows += threaded_rows(bench)
    rows.append(["time to score the test window in batch", *better(n / t["batch_per_second"], n / b["batch_per_second"], lambda x: f"{x:.2f} s", higher=False)])
    return table(["metric (test window)", TFIDF, BERT], rows)


def threaded_rows(bench: dict) -> list[list[str]]:
    """latency and throughput rows, shared by the default and the 1 thread table"""
    t, b = bench["models"]["tfidf"], bench["models"]["bert"]
    p50 = [x["single_latency"]["p50_ms"] for x in (t, b)]
    cells = [latency(x["single_latency"]) for x in (t, b)]
    if cells[0] != cells[1]:
        win = 0 if p50[0] < p50[1] else 1  # bold goes by p50, p95 is noisier
        cells[win] = f"**{cells[win]}**"
    return [["latency, one complaint at a time, p50 / p95", *cells],
            ["batch throughput", *better(t["batch_per_second"], b["batch_per_second"], per_sec)]]


def cost_1_thread(r: Results) -> str:
    return table(["metric (test window)", TFIDF, BERT], threaded_rows(r["bench_1_thread"]))


def full_windows(r: Results) -> str:
    """complaints per window in the shards, how many the full run used and the credit reporting share"""
    fb = r["full/baseline_product"]
    rows = []
    for w, name in (("train", "train"), ("val", "validation"), ("test", "test")):
        avail, used = fb["class_counts_available"][w], fb["class_counts"][w]
        na, nu = sum(avail.values()), sum(used.values())
        share_a, share_u = avail["credit_reporting"] / na, used["credit_reporting"] / nu
        if nu == na:
            rows.append([name, f"{na:,}", "all", pct(share_u)])
        else:
            rows.append([name, f"{na:,}", f"{nu:,}, random sample", f"{pct(share_a)} available, {pct(share_u)} used"])
    return table(["window", "complaints in the shards", "used", "credit reporting share"], rows)


def full_compare(r: Results) -> str:
    """the full and the extract model, each on the full test window and on the extract test rows"""
    fb = r["full/baseline_product"]
    c = fb["comparisons"]
    cols = [("full model, full test", fb["test"]), ("extract model, full test", c["extract_model_on_full_test"]),
            ("full model, extract test rows", c["full_model_on_extract_test_rows"]),
            ("extract model, extract test rows", c["extract_model_on_extract_test"])]
    rows = [[name, *[f3(run[k]) for _, run in cols]] for name, k in
            (("accuracy", "accuracy"), ("macro F1", "macro_f1"), ("weighted F1", "weighted_f1"), ("top-3 accuracy", "top3_accuracy"))]
    return table(["test window metric", *[f"{h} ({run['n']:,})" for h, run in cols]], rows)


def full_per_class(r: Results) -> str:
    return table(["class", "precision", "recall", "F1", "support"], per_class_rows(r["full/baseline_product"]["test"]["per_class"]))


def split_gap(r: Results) -> str:
    """time split against the mean and range of the random splits"""
    sg = r["split_gap"]
    s = sg["summary"]
    rows = [[name, f3(s[k]["time"]), f3(s[k]["random_mean"]), f"{f3(s[k]['random_min'])} to {f3(s[k]['random_max'])}", signed(s[k]["gap"])]
            for name, k in (("macro F1", "test_macro_f1"), ("accuracy", "test_accuracy"), ("top-3 accuracy", "test_top3_accuracy"))]
    n = len(sg["random"])
    return table(["metric (test window)", "time split", f"random split, mean of {n} seeds", "random split range", "gap (random minus time)"], rows)


def split_gap_per_class(r: Results) -> str:
    """per class test f1, biggest gap first"""
    sg = r["split_gap"]
    time = sg["time"]["test"]["per_class_f1"]
    rand = {c: mean(run["test"]["per_class_f1"][c] for run in sg["random"].values()) for c in time}
    order = sorted(time, key=lambda c: rand[c] - time[c], reverse=True)
    rows = [[c, f3(time[c]), f3(rand[c]), signed(rand[c] - time[c])] for c in order]
    return table(["class", "time split", f"random split, mean of {len(sg['random'])} seeds", "gap"], rows)


def issue_summary(r: Results) -> str:
    """issue top-1 and top-3 with the true and the predicted product, against the no text guess"""
    test = r["issue_model"]["test"]
    rows = [[f"issue model, {k.replace('_', ' ')}", f3(x["top1_accuracy"]), f3(x["top3_accuracy"]),
             f3(x["majority_top1_accuracy"]), f3(x["majority_top3_accuracy"])]
            for k, x in ((k, test[k]) for k in ("true_product", "predicted_product"))]
    head = f"test window, {test['true_product']['n']:,} complaints"
    return table([head, "top-1", "top-3", "most common issue, top-1", "3 most common issues, top-3"], rows)


def issue_per_product(r: Results) -> str:
    im = r["issue_model"]
    tp, pp = im["test"]["true_product"]["per_product"], im["test"]["predicted_product"]["per_product"]
    rows = [[c, str(im["issues_per_product"][c]), f3(tp[c]["top1_accuracy"]), f3(tp[c]["top3_accuracy"]),
             f3(pp[c]["top1_accuracy"]), f3(pp[c]["top3_accuracy"]), f3(tp[c]["majority_top1_accuracy"])] for c in tp]
    return table(["product", "issues in train", "top-1, true product", "top-3, true product", "top-1, predicted product",
                  "top-3, predicted product", "most common issue, true product"], rows)


def issue_drift(r: Results) -> str:
    """issue names and stable issues the train window never had"""
    drift = r["issue_labels"]["drift"]
    unseen = lambda x: f"{x['unseen_rows']:,} ({pct(x['unseen_share']).rstrip('%')} percent)" if x["unseen_rows"] else "0"
    rows = [[f"{name} window", f"{drift[w]['raw_issue']['rows']:,}", unseen(drift[w]["raw_issue"]), unseen(drift[w]["stable_issue"])]
            for w, name in (("val", "validation"), ("test", "test"))]
    return table(["", "complaints", "issue name new to the train window (same product)", "stable issue new to the train window"], rows)


def ablation(r: Results) -> str:
    modes = r["redaction_ablation"]["modes"]
    rows = [[MODES.get(m, m), f3(x["val"]["macro_f1"]), f3(x["test"]["macro_f1"]), f3(x["test"]["accuracy"]), f3(x["test"]["top3_accuracy"])]
            for m, x in modes.items()]
    return table(["mode", "val macro F1", "test macro F1", "test accuracy", "test top-3 accuracy"], rows)


def ablation_per_class(r: Results) -> str:
    modes = r["redaction_ablation"]["modes"]
    first = next(iter(modes.values()))["test"]["per_class_f1"]
    rows = [[c, *[f3(x["test"]["per_class_f1"][c]) for x in modes.values()]] for c in first]
    return table(["class", *modes], rows)


BLOCKS = {  # marker name in the readme -> table writer
    "tuning": tuning,
    "tuned_vs_before": tuned_vs_before,
    "tfidf_per_class": tfidf_per_class,
    "swaps": swaps,
    "rule_tags": rule_tags,
    "hand_labels": hand_labels,
    "bert_vs_tfidf": bert_vs_tfidf,
    "bert_per_class": bert_per_class,
    "bootstrap": bootstrap,
    "calibration": calibration,
    "cost": cost,
    "cost_1_thread": cost_1_thread,
    "full_windows": full_windows,
    "full_compare": full_compare,
    "full_per_class": full_per_class,
    "split_gap": split_gap,
    "split_gap_per_class": split_gap_per_class,
    "issue_summary": issue_summary,
    "issue_per_product": issue_per_product,
    "issue_drift": issue_drift,
    "ablation": ablation,
    "ablation_per_class": ablation_per_class,
}


def fill(text: str, results_dir: str | Path) -> str:
    """every marked block rewritten from the results, text outside the markers left alone"""
    names = OPEN.findall(text)
    closed = [m.group(1) for m in MARKER.finditer(text)]
    if names != closed:
        raise ValueError(f"start marker with no matching end: {sorted(set(names) - set(closed)) or names}")
    unknown = sorted(set(names) - set(BLOCKS))
    if unknown:
        raise ValueError(f"no table writer for {unknown}, known: {sorted(BLOCKS)}")
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"marker used twice: {dupes}")
    r = Results(results_dir)
    return MARKER.sub(lambda m: f"<!-- results:{m.group(1)} -->\n\n{BLOCKS[m.group(1)](r)}\n\n<!-- /results:{m.group(1)} -->", text)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--readme", default=DEFAULT_README)
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--check", action="store_true", help="fail if a table in the readme differs from a fresh render")
    args = ap.parse_args(argv)

    path = Path(args.readme)
    old = path.read_text()
    try:
        new = fill(old, args.results_dir)
    except ValueError as e:
        sys.exit(str(e))
    n = len(MARKER.findall(old))
    if args.check:
        if new != old:
            sys.exit(f"{path} tables are out of date, run python -m complaint_sorter.readme_tables")
        print(f"{path}: {n} tables match {args.results_dir}")
        return
    path.write_text(new)
    print(f"wrote {n} tables in {path}")


if __name__ == "__main__":
    main()
