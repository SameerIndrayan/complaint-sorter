"""tf-idf word and character n-grams feeding a class weighted logistic regression"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def build_pipeline(alpha: float = 0.25, max_features: int = 100_000) -> Pipeline:
    """word 1-2 grams catch phrases like late fee, char 3-5 grams catch typos and odd spellings"""
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
                                 max_features=max_features, token_pattern=r"(?u)\b\w\w+\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                 max_features=max_features)),
    ])
    clf = LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=2000)  # alpha is 1/C, balanced so small classes still count
    return Pipeline([("tfidf", features), ("clf", clf)])


class TfidfBaseline:
    """thin wrapper so the app and the report do not touch sklearn internals"""

    def __init__(self, alpha: float = 0.25, max_features: int = 100_000):
        self.pipe = build_pipeline(alpha, max_features)

    def fit(self, texts: list[str], labels: list[str]) -> "TfidfBaseline":
        self.pipe.fit(texts, labels)
        return self

    @property
    def classes(self) -> list[str]:
        return list(self.pipe.named_steps["clf"].classes_)

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.pipe.predict(texts)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipe.predict_proba(texts)

    def top_k(self, texts: list[str], k: int = 3) -> list[list[tuple[str, float]]]:
        """k most likely classes per text, highest first"""
        proba = self.predict_proba(texts)
        order = np.argsort(-proba, axis=1)[:, :k]  # descending by probability
        cls = self.classes
        return [[(cls[j], float(row[j])) for j in idx] for row, idx in zip(proba, order)]

    def top_terms(self, text: str, label: str, n: int = 8) -> list[tuple[str, float]]:
        """word features that pushed this text toward label, as tf-idf value times weight"""
        word_vec: TfidfVectorizer = self.pipe.named_steps["tfidf"].transformer_list[0][1]
        clf: LogisticRegression = self.pipe.named_steps["clf"]
        x = word_vec.transform([text]).tocsr()  # only the word block, char grams are hard to read
        row = self.classes.index(label)
        coef = clf.coef_[row, : len(word_vec.vocabulary_)]  # word block comes first in the union
        contrib = x.data * coef[x.indices]
        names = word_vec.get_feature_names_out()
        order = np.argsort(-contrib)[:n]
        return [(str(names[x.indices[i]]), float(contrib[i])) for i in order if contrib[i] > 0]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "TfidfBaseline":
        return joblib.load(path)
