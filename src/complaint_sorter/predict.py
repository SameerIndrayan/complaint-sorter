"""turn one pasted complaint into a routing answer the app can show"""

from __future__ import annotations

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.clean import clean_text
from complaint_sorter.labels import DISPLAY


def route(model: TfidfBaseline, text: str, mode: str = "mask", k: int = 3, n_terms: int = 8) -> dict:
    """predicted product with confidence, the next best guesses and the terms behind it"""
    if not clean_text(text, "drop"):
        raise ValueError("no words left once the placeholders are removed")  # only XXXX or blank
    cleaned = clean_text(text, mode)  # same cleaning the model was trained with
    ranked = model.top_k([cleaned], k=k)[0]
    best, conf = ranked[0]
    return {
        "product": best,
        "product_name": DISPLAY.get(best, best),
        "confidence": conf,
        "top": [{"product": c, "product_name": DISPLAY.get(c, c), "confidence": p} for c, p in ranked],
        "terms": [t for t, _ in model.top_terms(cleaned, best, n=n_terms)],
        "cleaned": cleaned,
    }
