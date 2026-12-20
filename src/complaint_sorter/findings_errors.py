"""the errors part of docs/FINDINGS.md: rule tags, hand labelled causes and one quoted complaint per cause"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

from complaint_sorter.errors import CAUSES
from complaint_sorter.markdown import NAMES, QUOTE_CHARS, f3, md_escape, pct, shorten, table

SAMPLE_CSV = "error_sample.csv"
TAG_TEXT = {
    "taxonomy_drift": "product name never seen in the train window",
    "heavy_redaction": "at least 1 token in 10 is a XXXX placeholder",
    "multi_product": "strong words of both the true and the predicted class",
    "near_duplicate_issue": "the issue name also exists under the predicted product",
    "two_class_terms": "strong words of two or more classes",
    "issue_in_other_class": "the issue name also exists under another product",
}


def read_sample(path: str | Path) -> list[dict]:
    """the hand labelled error sample as dicts in file order"""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def read_narratives(path: str | Path, ids: set[int]) -> dict[int, str]:
    """narrative text for the wanted complaint ids only, the extract is gzipped csv"""
    opener = gzip.open if str(path).endswith(".gz") else open
    out = {}
    with opener(path, "rt", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = int(row["complaint_id"])
            if cid in ids:
                out[cid] = row["narrative"]
    missing = ids - set(out)
    if missing:
        raise SystemExit(f"{len(missing)} sampled complaints not in {path}, e.g. {sorted(missing)[0]}")
    return out


def pick_quotes(sample: list[dict]) -> list[dict]:
    """first row of each hand cause in csv order, the csv is sorted by id so the pick is fixed"""
    picked = {}
    for row in sample:
        picked.setdefault(row["cause"], row)  # keep only the first per cause
    return [picked[c] for c in CAUSES if c in picked]  # fixed CAUSES order so the quotes do not move when counts change


def load_quotes(results_dir: str | Path, data: str | Path) -> tuple[list[dict], dict[int, str]]:
    """the labelled sample and the narratives of the rows that get quoted, both empty while labels are missing or unfinished"""
    path = Path(results_dir) / SAMPLE_CSV
    sample = read_sample(path) if path.exists() else []
    if not sample or any(not row["cause"] for row in sample):
        return [], {}  # labels not finished, no quotes
    return sample, read_narratives(data, {int(row["complaint_id"]) for row in pick_quotes(sample)})


def rule_tag_lines(er: dict) -> list[str]:
    """errors per rule tag for both models, the tf-idf error rate with and without each tag, and the overlap of the two"""
    lines = ["## Errors", "", "### Rule tags on every test error", "",
             "Each tag is a simple rule, a candidate cause rather than a proof.", ""]
    rows = []
    for tag in er["models"]["tfidf"]["tags"]:
        cells = [f"{tag} ({TAG_TEXT.get(tag, '')})"]
        for m in ("tfidf", "bert"):
            x = er["models"].get(m)
            cells.append(f"{x['tags'][tag]['errors_tagged']} ({pct(x['tags'][tag]['share_of_errors'], 0)})" if x else "")
        rows.append(cells)
    errs = [str(er["models"][m]["errors"]) if m in er["models"] else "" for m in ("tfidf", "bert")]
    rows.append(["errors in total", *errs])
    lines += [table(["tag", f"{NAMES['tfidf']} errors", f"{NAMES['bert']} errors"], rows), "",
              "Error rate of the TF-IDF model with and without each tag, over all test complaints:", ""]
    base = er["models"]["tfidf"]["base_tags"]
    lines += [table(["tag", "complaints tagged", "error rate when tagged", "error rate when not"],
                    [[f"{t} ({TAG_TEXT.get(t, '')})", str(x["rows"]), pct(x["error_rate_when_tagged"]),
                      pct(x["error_rate_when_not"])] for t, x in base.items()])]
    ov = er.get("overlap")
    if ov:
        lines += ["", f"{ov['both_wrong']} complaints are wrong for both models, {ov['both_wrong_same_class']} of them with the same "
                  f"wrong class. {ov['only_tfidf_wrong']} are wrong only for the {NAMES['tfidf']} and {ov['only_bert_wrong']} only for the "
                  f"{NAMES['bert']}."]
    return lines


def hand_label_lines(hand: dict) -> list[str]:
    """cause shares with wilson intervals and the causes inside the biggest swaps of the sample"""
    right = hand.get("bert_right_on_sample", {})
    rows = [[c, CAUSES[c], str(s["count"]), f"{pct(s['ci95'][0], 0)} to {pct(s['ci95'][1], 0)}",
             f3(s["median_confidence"]) if s["median_confidence"] is not None else "", str(right.get(c, ""))]
            for c, s in sorted(hand["causes"].items(), key=lambda kv: -kv[1]["count"])]  # biggest group first
    lines = ["### Hand labelled causes", "",
             f"{hand['n']} {NAMES['tfidf']} errors drawn at random (seed {hand['seed']}) from {hand['drawn_from_errors']}, "
             f"each read in full and given one main cause in [error_sample.csv](results/{SAMPLE_CSV}). "
             "Intervals are 95% Wilson intervals.", "",
             table(["cause", "meaning", f"of {hand['n']}", "95% interval", "median confidence", "BERT right"], rows), "",
             "Causes inside the biggest swaps of the sample:", ""]
    lines += [table(["true -> predicted", "errors in sample", "causes"],
                    [[f"{s['true']} -> {s['predicted']}", str(s["count"]),
                      ", ".join(f"{c} {k}" for c, k in s["causes"].items())] for s in hand["top_swaps"]])]
    return lines


def quote_lines(sample: list[dict], narratives: dict[int, str]) -> list[str]:
    """one quoted complaint per hand cause, escaped so the text shows as the consumer typed it"""
    lines = ["### Quoted complaints", "",
             "The first sampled complaint of each cause, by complaint id. Text as published by the CFPB, XXXX is their redaction, "
             f"cut to about {QUOTE_CHARS} characters.", ""]
    for row in pick_quotes(sample):
        cid = int(row["complaint_id"])
        lines += [f"**{row['cause']}**, complaint {cid} ({row['date_received']}), filed as {row['true_class']}, "
                  f"predicted {row['predicted']} at {float(row['confidence']):.2f}. Note: {row['note'].rstrip('.')}.", "",
                  f"> {md_escape(shorten(narratives[cid]))}", ""]
    return lines


def section_errors(er: dict, sample: list[dict], narratives: dict[int, str]) -> str:
    """rule tags always, hand labels once errors.json has them, quotes once every sampled row has a cause"""
    lines = rule_tag_lines(er)
    hand = er.get("hand_labels")
    if hand:
        lines += ["", *hand_label_lines(hand)]
        if sample:
            lines += ["", *quote_lines(sample, narratives)]
    return "\n".join(lines).rstrip()  # the quotes end on a blank line
