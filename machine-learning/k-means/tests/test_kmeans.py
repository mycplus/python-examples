"""Tests for kmeans.py: the worked example, agreement with scikit-learn from
the same starting centres, the properties Lloyd's algorithm guarantees,
k-means++ sampling odds, empty clusters, edge cases and input validation."""

import subprocess
import sys
import unittest
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.datasets import load_wine, make_blobs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from data import digits_split, write_cpp_inputs
from kmeans import (
    KMeans,
    kmeans_plusplus,
    lloyd,
    random_init,
    squared_distances,
    update_centers,
)
from worked_example import POINTS


def standardised_wine() -> np.ndarray:
    X = np.asarray(load_wine().data, dtype=np.float64)
    out: np.ndarray = (X - X.mean(axis=0)) / X.std(axis=0)
    return out


def blobs() -> np.ndarray:
    X, _ = make_blobs(600, n_features=5, centers=6, cluster_std=2.0, random_state=3)
    return np.asarray(X, dtype=np.float64)


class WorkedExample(unittest.TestCase):
    def test_hand_computed_result(self) -> None:
        fit = lloyd(POINTS, POINTS[[0, 1]])
        self.assertEqual(fit.n_iter, 3)
        assert_allclose(fit.history, [40.0, 5.4375, 8 / 3])
        assert_allclose(fit.centers, [[4 / 3, 4 / 3], [13 / 3, 11 / 3]])
        assert_array_equal(fit.labels, [0, 0, 0, 1, 1, 1])

    def test_squared_distances(self) -> None:
        d = squared_distances(POINTS, POINTS[[0]])[:, 0]
        assert_allclose(d, [0, 1, 1, 13, 25, 18])


class AgainstScikitLearn(unittest.TestCase):
    """From the same start, the same labels, centres, inertia and iteration count.

    Standardised and synthetic data have no exact distance ties; on integer
    data scikit-learn can break a tie the other way (see the article)."""

    def check(self, X: np.ndarray, k: int, seeds: range) -> None:
        for seed in seeds:
            start = kmeans_plusplus(X, k, np.random.default_rng(seed))
            ours = lloyd(X, start)
            ref = SklearnKMeans(k, init=start, n_init=1, algorithm="lloyd").fit(X)
            with self.subTest(seed=seed):
                assert_array_equal(ours.labels, ref.labels_)
                assert_allclose(ours.centers, ref.cluster_centers_, rtol=0, atol=1e-10)
                assert_allclose(ours.inertia, ref.inertia_, rtol=1e-10)
                self.assertEqual(ours.n_iter, ref.n_iter_)

    def test_wine(self) -> None:
        self.check(standardised_wine(), 3, range(10))

    def test_blobs_where_the_tolerance_stops_the_loop(self) -> None:
        self.check(blobs(), 6, range(10))


class LloydProperties(unittest.TestCase):
    def test_inertia_never_increases(self) -> None:
        X, _, _, _ = digits_split()
        for seed in range(5):
            fit = lloyd(X, random_init(X, 10, np.random.default_rng(seed)))
            self.assertTrue(np.all(np.diff(fit.history) <= 1e-9 * fit.history[0]))
            self.assertLessEqual(fit.inertia, fit.history[-1] * (1 + 1e-12))

    def test_converged_state_is_a_fixed_point(self) -> None:
        X = standardised_wine()
        fit = lloyd(X, kmeans_plusplus(X, 3, np.random.default_rng(0)), tol=0.0)
        assert_array_equal(fit.labels, squared_distances(X, fit.centers).argmin(axis=1))
        for j in range(3):
            assert_allclose(fit.centers[j], X[fit.labels == j].mean(axis=0), atol=1e-12)

    def test_labels_match_the_returned_centres_when_stopped_early(self) -> None:
        X = blobs()
        fit = lloyd(X, random_init(X, 6, np.random.default_rng(1)), max_iter=1)
        self.assertEqual(fit.n_iter, 1)
        two = lloyd(X, fit.centers, max_iter=2)
        self.assertEqual((two.n_iter, len(two.history)), (2, 2))
        assert_array_equal(fit.labels, squared_distances(X, fit.centers).argmin(axis=1))
        d = squared_distances(X, fit.centers)[np.arange(len(X)), fit.labels]
        assert_allclose(fit.inertia, d.sum())

    def test_stopping_rule_ignores_the_units(self) -> None:
        X, _, _, _ = digits_split()
        for seed in range(5):
            start = random_init(X, 10, np.random.default_rng(seed))
            fit = lloyd(X, start)
            for scale in (1e-3, 1e3):
                scaled = lloyd(X * scale, start * scale)
                with self.subTest(seed=seed, scale=scale):
                    self.assertEqual(scaled.n_iter, fit.n_iter)
                    assert_array_equal(scaled.labels, fit.labels)

    def test_predict_returns_the_training_labels(self) -> None:
        X = blobs()
        model = KMeans(6, random_state=2).fit(X)
        assert_array_equal(model.predict(X), model.labels_)
        assert_array_equal(
            KMeans(2, init=POINTS[[0, 1]]).fit(POINTS).predict([[0, 0], [6, 6]]), [0, 1]
        )

    def test_k_equal_to_one_and_to_n(self) -> None:
        X = blobs()[:40]
        one = KMeans(1).fit(X)
        assert_allclose(one.cluster_centers_[0], X.mean(axis=0))
        every = KMeans(len(X), random_state=0).fit(X)
        self.assertAlmostEqual(every.inertia_, 0.0)

    def test_empty_cluster_takes_the_farthest_row(self) -> None:
        X = np.array([[0.0], [1.0], [2.0], [10.0]])
        start = np.array([[1.0], [100.0]])  # the second centre attracts nobody
        fit = lloyd(X, start, max_iter=1)
        assert_allclose(fit.centers[:, 0], [1.0, 10.0])
        self.assertEqual(len(set(fit.labels.tolist())), 2)

    def test_relocation_never_empties_the_donor(self) -> None:
        # Two empty clusters; the second-farthest row is the only member of
        # its cluster, so it must be skipped rather than moved.
        X = np.array([[0.0], [1.0], [100.0]])
        start = np.array([[0.0], [0.0], [50.0]])
        labels = np.array([0, 0, 2])
        d2_min = np.array([0.0, 1.0, 2500.0])
        centers = update_centers(X, labels, start, d2_min)
        self.assertEqual(sorted(centers[:, 0].tolist()), [0.0, 1.0, 100.0])
        fit = lloyd(X, start, max_iter=1)
        self.assertEqual(len(set(fit.labels.tolist())), 3)
        for centre in fit.centers[:, 0]:
            self.assertIn(centre, X[:, 0])

    def test_duplicate_rows(self) -> None:
        X = np.repeat(np.array([[0.0, 0.0], [5.0, 5.0], [9.0, 0.0]]), 4, axis=0)
        for seed in range(20):
            model = KMeans(3, random_state=seed).fit(X)
            self.assertAlmostEqual(model.inertia_, 0.0)


class Seeding(unittest.TestCase):
    def test_plusplus_never_picks_a_row_already_covered(self) -> None:
        X = np.repeat(np.array([[0.0, 0.0], [5.0, 5.0], [9.0, 0.0]]), 4, axis=0)
        for seed in range(50):
            c = kmeans_plusplus(X, 3, np.random.default_rng(seed))
            self.assertEqual(len(np.unique(c, axis=0)), 3)

    def test_plusplus_draws_with_squared_distance_odds(self) -> None:
        # first centre fixed at A by giving A all the weight of the first draw
        rng = np.random.default_rng(0)
        counts = np.zeros(6)
        trials = 20_000
        for _ in range(trials):
            c = kmeans_plusplus(POINTS, 2, rng)
            if np.array_equal(c[0], POINTS[0]):
                counts[np.flatnonzero((POINTS == c[1]).all(axis=1))[0]] += 1
        expected = np.array([0, 1, 1, 13, 25, 18]) / 58
        assert_allclose(counts / counts.sum(), expected, atol=0.025)

    def test_plusplus_lowers_the_seeding_cost_on_separated_blobs(self) -> None:
        X, _ = make_blobs(600, n_features=5, centers=6, cluster_std=0.5, random_state=3)
        cost: dict[str, list[float]] = {"random": [], "pp": []}
        for s in range(30):
            r = random_init(X, 6, np.random.default_rng(s))
            p = kmeans_plusplus(X, 6, np.random.default_rng(s))
            cost["random"].append(float(squared_distances(X, r).min(axis=1).sum()))
            cost["pp"].append(float(squared_distances(X, p).min(axis=1).sum()))
        self.assertLess(np.mean(cost["pp"]), 0.8 * np.mean(cost["random"]))

    def test_random_init_picks_distinct_rows(self) -> None:
        X = np.arange(24.0).reshape(12, 2)
        for seed in range(30):
            c = random_init(X, 10, np.random.default_rng(seed))
            self.assertEqual(len(np.unique(c, axis=0)), 10)

    def test_n_init_keeps_the_lowest_inertia(self) -> None:
        X, _, _, _ = digits_split()
        best = KMeans(10, init="random", n_init=5, random_state=4).fit(X)
        rng = np.random.default_rng(4)
        singles = [lloyd(X, random_init(X, 10, rng)).inertia for _ in range(5)]
        self.assertAlmostEqual(best.inertia_, min(singles))

    def test_same_seed_same_result(self) -> None:
        X = blobs()
        a = KMeans(6, n_init=3, random_state=11).fit(X)
        b = KMeans(6, n_init=3, random_state=11).fit(X)
        assert_array_equal(a.labels_, b.labels_)
        assert_array_equal(a.cluster_centers_, b.cluster_centers_)


class InputValidation(unittest.TestCase):
    def test_rejects_bad_input_and_settings(self) -> None:
        X = blobs()[:10]
        bad: list[tuple[Callable[[], object], str]] = [
            (lambda: KMeans(2).fit(np.array([1.0, 2.0])), "2-D"),
            (lambda: KMeans(2).fit(np.empty((0, 2))), "2-D"),
            (lambda: KMeans(2).fit(np.array([[1.0, np.nan], [0.0, 0.0]])), "NaN"),
            (lambda: KMeans(0).fit(X), "between 1 and 10"),
            (lambda: KMeans(11).fit(X), "between 1 and 10"),
            (lambda: KMeans(2, init="forgy").fit(X), "unknown init"),
            (lambda: KMeans(2, init=np.zeros((3, 5))).fit(X), "shape"),
            (lambda: KMeans(2, n_init=0).fit(X), "at least 1"),
            (lambda: KMeans(2).fit(X).predict(np.zeros((1, 4))), "number of features"),
        ]
        for fn, message in bad:
            with self.assertRaisesRegex(ValueError, message):
                fn()


class Programs(unittest.TestCase):
    def test_programs_print_the_expected_output(self) -> None:
        for name in ("worked_example", "lloyd_report", "sklearn_example"):
            out = subprocess.run(
                [sys.executable, str(ROOT / f"{name}.py")],
                capture_output=True,
                text=True,
                check=True,
                cwd=ROOT,
            ).stdout
            expected = (HERE / "expected" / f"{name}.txt").read_text(encoding="utf-8")
            with self.subTest(program=name):
                self.assertEqual(
                    out.replace("\r\n", "\n"), expected.replace("\r\n", "\n")
                )

    def test_committed_cpp_inputs_are_up_to_date(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            write_cpp_inputs(Path(tmp))
            for name in ("digits_train.csv", "digits_start.csv"):
                with self.subTest(file=name):
                    fresh = (Path(tmp) / name).read_bytes()
                    self.assertEqual(fresh, (ROOT / "data" / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
