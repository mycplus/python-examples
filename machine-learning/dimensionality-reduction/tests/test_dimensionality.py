"""Tests for the hand check, trustworthiness, PCA variance, embeddings and baselines."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap
from sklearn.manifold import trustworthiness as sklearn_trustworthiness

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import embedding_metrics as em


class TestHand(unittest.TestCase):
    def test_explained_variance(self) -> None:
        X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 0.0], [3.0, 1.0]])
        mean = X.mean(axis=0)
        centered = X - mean
        covariance = centered.T @ centered / len(X)
        self.assertEqual(covariance.tolist(), [[1.25, 0.0], [0.0, 0.25]])
        eigenvalues = np.linalg.eigvalsh(covariance)[::-1]
        self.assertEqual([round(float(v), 4) for v in eigenvalues], [1.25, 0.25])
        evr = eigenvalues / eigenvalues.sum()
        self.assertEqual([round(float(v), 4) for v in evr], [0.8333, 0.1667])
        score = centered @ np.linalg.eigh(covariance)[1][:, -1]
        recon = np.outer(score, np.linalg.eigh(covariance)[1][:, -1])
        self.assertEqual(round(float(np.mean((centered - recon) ** 2)), 4), 0.125)

    def test_trustworthiness(self) -> None:
        original = np.array([[0.0], [1.0], [3.0], [6.0], [10.0], [15.0]])
        embedded = np.array([[0.0], [1.0], [3.0], [2.0], [4.0], [5.0]])
        trust = em.trustworthiness(original, embedded, 1)
        self.assertEqual(round(trust, 4), 0.75)
        self.assertEqual(round(float(sklearn_trustworthiness(original, embedded, n_neighbors=1)), 4), 0.75)


class TestTrust(unittest.TestCase):
    def test_small_random_cross_check(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(60, 6))
        Z = rng.normal(size=(60, 2))
        for k in (3, 5, 10):
            self.assertAlmostEqual(em.trustworthiness(X, Z, k), float(sklearn_trustworthiness(X, Z, n_neighbors=k)), places=8)
            self.assertAlmostEqual(em.continuity(X, Z, k), float(sklearn_trustworthiness(Z, X, n_neighbors=k)), places=8)

    def test_identity_embedding(self) -> None:
        rng = np.random.default_rng(1)
        X = rng.normal(size=(40, 4))
        pca = PCA(n_components=4, svd_solver="full").fit_transform(X)
        self.assertAlmostEqual(em.trustworthiness(X, pca, 5), 1.0, places=8)
        self.assertAlmostEqual(em.continuity(X, pca, 5), 1.0, places=8)

    def test_random_scatter_floor(self) -> None:
        rng = np.random.default_rng(2)
        X = rng.normal(size=(120, 5))
        Z = rng.normal(size=(120, 2))
        self.assertAlmostEqual(em.trustworthiness(X, Z, 5), float(sklearn_trustworthiness(X, Z, n_neighbors=5)), places=8)
        self.assertLess(abs(em.trustworthiness(X, Z, 5) - 0.5), 0.1)


class TestDigitsPCA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.X, cls.y = load_digits(return_X_y=True)

    def test_variance(self) -> None:
        self.assertEqual(self.X.shape, (1797, 64))
        self.assertEqual(round(float(np.sum(self.X.var(axis=0))), 4), 1201.4787)
        self.assertEqual(round(float(np.mean(self.X.var(axis=0))), 4), 18.7731)
        pca = PCA(svd_solver="full").fit(self.X)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        for k, value in ((2, 0.2851), (5, 0.545), (10, 0.7382), (20, 0.8943), (40, 0.9882)):
            self.assertEqual(round(float(cumulative[k - 1]), 4), value)

    def test_pca_rows(self) -> None:
        expected = {
            2: (0.2851, 13.421, 0.83, 0.9505),
            5: (0.545, 8.5424, 0.9743, 0.9914),
            10: (0.7382, 4.9143, 0.9966, 0.9982),
            20: (0.8943, 1.9843, 0.9995, 0.9996),
            30: (0.9591, 0.7681, 0.9999, 0.9999),
            40: (0.9882, 0.2215, 1.0, 1.0),
        }
        for k, values in expected.items():
            pca = PCA(n_components=k, svd_solver="full", random_state=0).fit(self.X)
            Z = pca.transform(self.X)
            mse = float(np.mean((self.X - pca.inverse_transform(Z)) ** 2))
            got = (
                round(float(pca.explained_variance_ratio_.sum()), 4),
                round(mse, 4),
                round(em.trustworthiness(self.X, Z, 10), 4),
                round(em.continuity(self.X, Z, 10), 4),
            )
            self.assertEqual(got, values)

    def test_pca2_matches_sklearn(self) -> None:
        Z = PCA(n_components=2, svd_solver="full", random_state=0).fit_transform(self.X)
        self.assertAlmostEqual(em.trustworthiness(self.X, Z, 10), float(sklearn_trustworthiness(self.X, Z, n_neighbors=10)), places=4)
        self.assertAlmostEqual(em.continuity(self.X, Z, 10), float(sklearn_trustworthiness(Z, self.X, n_neighbors=10)), places=4)


class TestOtherEmbeddings(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.X, _ = load_digits(return_X_y=True)

    def test_isomap(self) -> None:
        Z = Isomap(n_neighbors=10, n_components=2).fit_transform(self.X)
        trust = em.trustworthiness(self.X, Z, 10)
        cont = em.continuity(self.X, Z, 10)
        self.assertGreater(trust, 0.82)
        self.assertLess(trust, 0.86)
        self.assertGreater(cont, 0.95)
        self.assertLess(cont, 0.99)

    def test_tsne(self) -> None:
        Z = TSNE(n_components=2, random_state=0, init="pca", learning_rate="auto", perplexity=30, method="barnes_hut").fit_transform(self.X)
        trust = em.trustworthiness(self.X, Z, 10)
        cont = em.continuity(self.X, Z, 10)
        self.assertGreater(trust, 0.98)
        self.assertLess(trust, 0.999)
        self.assertGreater(cont, 0.97)
        self.assertLess(cont, 0.995)


class TestBaselinesAndK(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.X, _ = load_digits(return_X_y=True)
        cls.D_X = em.pairwise_distances(cls.X)

    def test_random_baselines(self) -> None:
        rng = np.random.default_rng(0)
        rows = []
        for name in ("projection", "scatter"):
            trusts, conts = [], []
            for _ in range(20):
                if name == "projection":
                    Z = self.X @ rng.normal(size=(64, 2)) / np.sqrt(64)
                else:
                    Z = rng.normal(size=(len(self.X), 2))
                D_Z = em.pairwise_distances(Z)
                trusts.append(em.trustworthiness_scores(self.D_X, D_Z, [10])[0])
                conts.append(em.continuity_scores(self.D_X, D_Z, [10])[0])
            rows.append((round(float(np.mean(trusts)), 4), round(float(np.mean(conts)), 4)))
        self.assertEqual(rows[0], (0.655, 0.8484))
        self.assertEqual(rows[1], (0.5008, 0.5018))

    def test_pca2_curve(self) -> None:
        Z = PCA(n_components=2, svd_solver="full", random_state=0).fit_transform(self.X)
        D_Z = em.pairwise_distances(Z)
        ks = [1, 10, 50, 100]
        trust = em.trustworthiness_scores(self.D_X, D_Z, ks)
        cont = em.continuity_scores(self.D_X, D_Z, ks)
        self.assertEqual([round(value, 4) for value in trust], [0.8333, 0.83, 0.833, 0.8354])
        self.assertEqual([round(value, 4) for value in cont], [0.9672, 0.9505, 0.9288, 0.9172])


if __name__ == "__main__":
    unittest.main()
