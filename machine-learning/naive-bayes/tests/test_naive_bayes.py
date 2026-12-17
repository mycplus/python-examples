"""Tests for the from-scratch Naive Bayes, vectorizing and the metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments
import naive_bayes

DOCS = ["the cat sat", "the cat slept", "the dog barked", "the dog ran"]
LABELS = np.array([0, 0, 1, 1])


def hand_counts():
    vectorizer = CountVectorizer()
    counts = vectorizer.fit_transform(DOCS).toarray()
    return vectorizer, counts


class TestHand(unittest.TestCase):
    def test_probability_and_prediction(self) -> None:
        vectorizer, counts = hand_counts()
        model = naive_bayes.ScratchMultinomialNB(alpha=1.0).fit(counts, LABELS)
        query = vectorizer.transform(["the dog slept"]).toarray()
        np.testing.assert_allclose(model.predict_proba(query)[0], [0.4, 0.6], atol=1e-12)
        self.assertEqual(int(model.predict(query)[0]), 1)

    def test_priors_and_theta(self) -> None:
        _, counts = hand_counts()
        model = naive_bayes.ScratchMultinomialNB(alpha=1.0).fit(counts, LABELS)
        np.testing.assert_allclose(model.prior_, [0.5, 0.5], atol=1e-12)
        vocabulary = ["barked", "cat", "dog", "ran", "sat", "slept", "the"]
        dog = vocabulary.index("dog")
        np.testing.assert_allclose(np.exp(model.feature_log_prob_[:, dog]), [1 / 13, 3 / 13], atol=1e-12)

    def test_matches_sklearn_hand(self) -> None:
        vectorizer, counts = hand_counts()
        scratch = naive_bayes.ScratchMultinomialNB(alpha=1.0).fit(counts, LABELS)
        library = MultinomialNB(alpha=1.0).fit(counts, LABELS)
        query = vectorizer.transform(["the dog slept"]).toarray()
        self.assertLess(float(np.max(np.abs(scratch.predict_proba(query) - library.predict_proba(query)))), 1e-12)

    def test_log_probabilities_normalise(self) -> None:
        vectorizer, counts = hand_counts()
        model = naive_bayes.ScratchMultinomialNB(alpha=1.0).fit(counts, LABELS)
        query = vectorizer.transform(["the dog slept"]).toarray()
        probabilities = np.exp(model.predict_log_proba(query))
        np.testing.assert_allclose(probabilities.sum(axis=1), [1.0], atol=1e-12)

    def test_matches_sklearn_random_counts(self) -> None:
        rng = np.random.default_rng(0)
        counts = rng.integers(0, 6, size=(120, 15))
        labels = rng.integers(0, 3, size=120)
        scratch = naive_bayes.ScratchMultinomialNB(alpha=0.5).fit(counts, labels)
        library = MultinomialNB(alpha=0.5).fit(counts, labels)
        self.assertGreater(float(np.mean(scratch.predict(counts) == library.predict(counts))), 0.99)
        self.assertLess(float(np.max(np.abs(scratch.predict_proba(counts) - library.predict_proba(counts)))), 1e-10)

    def test_smoothing_flattens_distribution(self) -> None:
        _, counts = hand_counts()
        sharp = naive_bayes.ScratchMultinomialNB(alpha=0.01).fit(counts, LABELS)
        flat = naive_bayes.ScratchMultinomialNB(alpha=100.0).fit(counts, LABELS)
        sharp_range = float(np.ptp(sharp.feature_log_prob_[0]))
        flat_range = float(np.ptp(flat.feature_log_prob_[0]))
        self.assertLess(flat_range, sharp_range)


class TestHelpers(unittest.TestCase):
    def test_vectorizer_shapes(self) -> None:
        train, test, vectorizer = naive_bayes.vectorize(
            ["the cat sat", "the dog ran", "the cat ran"], ["the dog sat", "the cat ran"]
        )
        self.assertEqual(train.shape[0], 3)
        self.assertEqual(test.shape[0], 2)
        self.assertEqual(train.shape[1], len(vectorizer.vocabulary_))

    def test_brier(self) -> None:
        probabilities = np.array([[1.0, 0.0], [0.5, 0.5]])
        labels = np.array([0, 1])
        self.assertAlmostEqual(experiments.brier(probabilities, labels), 0.25, places=6)

    def test_reliability_structure(self) -> None:
        probabilities = np.array([[0.99, 0.01], [0.6, 0.4], [0.55, 0.45]])
        labels = np.array([0, 0, 1])
        bins = experiments.reliability(probabilities, labels)
        self.assertTrue(isinstance(bins, list))
        for entry in bins:
            self.assertIn("confidence", entry)
            self.assertIn("accuracy", entry)
            self.assertGreaterEqual(entry["count"], 10)


if __name__ == "__main__":
    unittest.main()
