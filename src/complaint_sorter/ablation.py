"""redaction ablation: train the same baseline with keep, mask and drop on the same time split"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.clean import MODES, clean_text
from complaint_sorter.run import DEFAULT_DATA, choose_settings, evaluate_model, load_extract
from complaint_sorter.split import WINDOWS, describe, time_split
from complaint_sorter.tune import DEFAULT_OUT as DEFAULT_TUNING

DEFAULT_OUT = "docs/results/redaction_ablation.json"
_HAS_PLACEHOLDER = re.compile(r"XX")  # same test as clean.redaction_share, catches XXXX and XX/XX/XXXX


def ids_fingerprint(ids) -> str:
    """sha256 of the sorted complaint ids, equal fingerprints mean the exact same rows"""
    joined = ",".join(str(i) for i in sorted(int(x) for x in ids))
    return hashlib.sha256(joined.encode()).hexdigest()


def placeholder_rate(narratives) -> float:
    """share of narratives with at least one XX placeholder in them"""
    texts = [t for t in narratives if isinstance(t, str)]
    return sum(1 for t in texts if _HAS_PLACEHOLDER.search(t)) / len(texts) if texts else 0.0


def paired_counts(truth: list[str], pred_a: list[str], pred_b: list[str]) -> dict:
    """how many test complaints only a got right, only b got right, and how many changed label"""
    only_a = sum(1 for t, a, b in zip(truth, pred_a, pred_b, strict=True) if a == t and b != t)
    only_b = sum(1 for t, a, b in zip(truth, pred_a, pred_b, strict=True) if b == t and a != t)
    changed = sum(1 for a, b in zip(pred_a, pred_b, strict=True) if a != b)  # includes wrong to a different wrong
    return {"only_first_right": only_a, "only_second_right": only_b, "prediction_changed": changed}


def run_mode(df: pd.DataFrame, mode: str, settings: dict, max_features: int = 100_000) -> tuple[dict, dict]:
    """fit one mode on train, score val and test, keep the test predictions for the paired counts"""
    df = df.assign(text=[clean_text(t, mode) for t in df["narrative"]])
    parts = time_split(df, WINDOWS)  # split is on date only so the text mode cannot move a row
    model = TfidfBaseline(max_features=max_features, **settings)
    model.fit(parts["train"]["text"].tolist(), parts["train"]["product_class"].tolist())
    out = {
        "split": describe(parts),
        "row_ids": {name: ids_fingerprint(p["complaint_id"]) for name, p in parts.items()},
        "empty_texts": {name: int((p["text"].str.len() == 0).sum()) for name, p in parts.items()},  # drop could empty a narrative
        "train_vocab_word": len(model.pipe.named_steps["tfidf"].transformer_list[0][1].vocabulary_),
    }
    preds = {}
    for name in ("val", "test"):
        p = parts[name]
        scores = evaluate_model(model, p["text"].tolist(), p["product_class"].tolist())
        out[name] = {
            "n": scores["n"],
            "macro_f1": scores["macro_f1"],
            "accuracy": scores["accuracy"],
            "top3_accuracy": scores["top3_accuracy"],
            "per_class_f1": {r["class"]: r["f1"] for r in scores["per_class"]},
        }
    test = parts["test"]
    preds["truth"] = test["product_class"].tolist()
    preds["pred"] = model.predict(test["text"].tolist()).tolist()
    return out, preds


def ablation(df: pd.DataFrame, settings: dict, modes: tuple[str, ...] = MODES, max_features: int = 100_000) -> dict:
    """every mode with one fixed setting, plus paired counts of each mode against mask"""
    parts = time_split(df, WINDOWS)
    result = {
        "target": "product_class",
        "settings": dict(settings),
        "max_features": max_features,
        "narratives_with_placeholder": {name: placeholder_rate(p["narrative"]) for name, p in parts.items()},
        "modes": {},
        "test_vs_mask": {},
    }
    preds = {}
    for mode in modes:
        result["modes"][mode], preds[mode] = run_mode(df, mode, settings, max_features)
        m = result["modes"][mode]
        print(f"{mode:5s} val macro f1 {m['val']['macro_f1']:.4f} test macro f1 {m['test']['macro_f1']:.4f}")
    if "mask" in preds:
        for mode in modes:
            if mode != "mask":
                assert preds[mode]["truth"] == preds["mask"]["truth"]  # same rows in the same order
                result["test_vs_mask"][mode] = paired_counts(preds["mask"]["truth"], preds["mask"]["pred"], preds[mode]["pred"])
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--tuning", default=DEFAULT_TUNING, help="tuning.json whose best setting every mode uses")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    settings, source = choose_settings(args.tuning)
    result = ablation(load_extract(args.data), settings)
    result["data"] = args.data
    result["settings_from"] = source
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
