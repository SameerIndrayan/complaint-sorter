"""tf-idf word and character n-grams feeding a class weighted linear model"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

FEATURE_SETS = ("word", "word+char")
CLASSIFIERS = ("logreg", "svm_calibrated")


def build_features(features: str = "word+char", max_features: int = 100_000) -> FeatureUnion:
    """word 1-2 grams catch phrases like late fee, char 3-5 grams catch typos and odd spellings"""
    if features not in FEATURE_SETS:
        raise ValueError(f"features must be one of {FEATURE_SETS}, got {features!r}")
    blocks = [("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
                                       max_features=max_features, token_pattern=r"(?u)\b\w\w+\b"))]
    if features == "word+char":
        blocks.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                               max_features=max_features)))
    return FeatureUnion(blocks)  # word block always first so top_terms can slice it off


def build_classifier(classifier: str = "logreg", alpha: float = 0.25, class_weight: str | None = "balanced"):
    """alpha is the regularisation strength for both, bigger means simpler"""
    if class_weight not in ("balanced", None):
        raise ValueError(f"class_weight must be 'balanced' or None, got {class_weight!r}")
    if classifier == "logreg":
        return LogisticRegression(alpha=alpha, class_weight=class_weight, max_iter=2000)  # alpha is 1/C, balanced so small classes still count
    if classifier == "svm_calibrated":
        svm = LinearSVC(C=1.0 / alpha, class_weight=class_weight, max_iter=5000, random_state=0)  # same alpha scale as logreg
        return CalibratedClassifierCV(svm, method="sigmoid", cv=3)  # svm has no probabilities, 3 folds inside train fit a sigmoid per class
    raise ValueError(f"classifier must be one of {CLASSIFIERS}, got {classifier!r}")


def build_pipeline(alpha: float = 0.25, max_features: int = 100_000, features: str = "word+char",
                   classifier: str = "logreg", class_weight: str | None = "balanced") -> Pipeline:
    return Pipeline([("tfidf", build_features(features, max_features)),
                     ("clf", build_classifier(classifier, alpha, class_weight))])


def class_weights(clf) -> np.ndarray:
    """one row of term weights per class, for a fitted logreg or calibrated svm"""
    if isinstance(clf, CalibratedClassifierCV):
        return np.mean([c.estimator.coef_ for c in clf.calibrated_classifiers_], axis=0)  # average the svm from each fold
    return clf.coef_


class TfidfBaseline:
    """thin wrapper so the app and the report do not touch sklearn internals"""

    def __init__(self, alpha: float = 0.25, max_features: int = 100_000, features: str = "word+char",
                 classifier: str = "logreg", class_weight: str | None = "balanced"):
        self.settings = {"classifier": classifier, "features": features, "alpha": alpha, "max_features": max_features}
        if class_weight != "balanced":
            self.settings["class_weight"] = class_weight  # only shown when it is not the product model default
        self.pipe = build_pipeline(alpha, max_features, features, classifier, class_weight)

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
        weights = class_weights(self.pipe.named_steps["clf"])
        x = word_vec.transform([text]).tocsr()  # only the word block, char grams are hard to read
        row = self.classes.index(label)
        coef = weights[row, : len(word_vec.vocabulary_)]  # word block comes first in the union
        contrib = x.data * coef[x.indices]
        names = word_vec.get_feature_names_out()
        pairs = [(str(names[j]), float(c)) for j, c in zip(x.indices, contrib)]
        pairs.sort(key=lambda p: (-round(p[1], 10), p[0]))  # ties go by term name, argsort quicksort is not stable so ties came out in a different order on linux and mac
        return [(t, c) for t, c in pairs[:n] if c > 0]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "TfidfBaseline":
        return joblib.load(path)
