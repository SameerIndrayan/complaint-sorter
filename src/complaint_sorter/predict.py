"""turn one pasted complaint into a routing answer the app can show"""

from __future__ import annotations

from typing import Protocol

from complaint_sorter.clean import clean_text, has_words
from complaint_sorter.issue_model import IssueRouter
from complaint_sorter.labels import DISPLAY


class ProductModel(Protocol):
    def top_k(self, texts: list[str], k: int = 3) -> list[list[tuple[str, float]]]: ...  # TfidfBaseline and BertClassifier both have it


def route(model: ProductModel, text: str, mode: str = "mask", k: int = 3, n_terms: int = 8,
          issue_model: IssueRouter | None = None) -> dict:
    """predicted product with confidence, the next best guesses and the terms behind it, plus the issue if there is an issue model"""
    if not has_words(text):
        raise ValueError("no words left once the placeholders are removed")  # blank, only XXXX, or only punctuation like XXXX/XXXX
    cleaned = clean_text(text, mode)  # same cleaning both models were trained with
    ranked = model.top_k([cleaned], k=k)[0]
    ranked = [(str(c), p) for c, p in ranked]  # plain str, not numpy str
    best, conf = ranked[0]
    has_terms = hasattr(model, "top_terms")  # only the tf-idf model has one weight per term, bert has none to show
    out = {
        "product": best,
        "product_name": DISPLAY.get(best, best),
        "confidence": conf,
        "top": [{"product": c, "product_name": DISPLAY.get(c, c), "confidence": p} for c, p in ranked],
        "terms": [t for t, _ in model.top_terms(cleaned, best, n=n_terms)] if has_terms else [],
        "cleaned": cleaned,
    }
    if issue_model is not None:
        issues = issue_model.top_k([cleaned], [best], k=k)[0]  # tf-idf issue model of the predicted product, whichever model picked it
        out["issue_top"] = [{"issue": i, "issue_name": issue_model.display(best, i), "confidence": p} for i, p in issues]
        top = out["issue_top"][0] if issues else {"issue": None, "issue_name": None, "confidence": None}
        out["issue"], out["issue_name"], out["issue_confidence"] = top["issue"], top["issue_name"], top["confidence"]
        out["route_confidence"] = conf * top["confidence"] if issues else None  # chance both are right, only as good as the two calibrations
    return out
