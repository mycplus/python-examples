"""Naive Bayes from scratch on bag-of-words counts, and the newsgroup data."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

CATEGORIES = ["alt.atheism", "comp.graphics", "rec.sport.baseball", "sci.space"]
REMOVE = ("headers", "footers", "quotes")


def load_data():
    train = fetch_20newsgroups(subset="train", categories=CATEGORIES, remove=REMOVE)
    test = fetch_20newsgroups(subset="test", categories=CATEGORIES, remove=REMOVE)
    return train.data, test.data, np.array(train.target), np.array(test.target), list(train.target_names)


class ScratchMultinomialNB:
    """Multinomial Naive Bayes with Laplace smoothing on word counts."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, counts: np.ndarray, labels: np.ndarray) -> ScratchMultinomialNB:
        self.classes_ = np.unique(labels)
        self.prior_ = np.zeros(len(self.classes_))
        self.feature_log_prob_ = np.zeros((len(self.classes_), counts.shape[1]))
        for index, label in enumerate(self.classes_):
            rows = counts[labels == label]
            self.prior_[index] = len(rows) / len(labels)
            word_counts = rows.sum(axis=0) + self.alpha
            self.feature_log_prob_[index] = np.log(word_counts / word_counts.sum())
        return self

    def predict_log_proba(self, counts: np.ndarray) -> np.ndarray:
        joint = counts @ self.feature_log_prob_.T + np.log(self.prior_)
        joint -= joint.max(axis=1, keepdims=True)
        return joint - np.log(np.exp(joint).sum(axis=1, keepdims=True))

    def predict_proba(self, counts: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(counts))

    def predict(self, counts: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_log_proba(counts), axis=1)]


def vectorize(train_texts, test_texts, binary: bool = False, tfidf: bool = False):
    if tfidf:
        vectorizer = TfidfVectorizer(min_df=2, max_features=20000, stop_words="english")
        return vectorizer.fit_transform(train_texts), vectorizer.transform(test_texts), vectorizer
    vectorizer = CountVectorizer(
        min_df=2, max_features=20000, stop_words="english", binary=binary
    )
    return vectorizer.fit_transform(train_texts), vectorizer.transform(test_texts), vectorizer
