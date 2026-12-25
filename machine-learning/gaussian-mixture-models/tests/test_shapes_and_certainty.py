"""Tests for shapes_and_certainty.py: small live fits plus the stored results."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import shapes_and_certainty as study

DATA = json.loads((HERE / "results" / "shapes_and_certainty-ubuntu.json").read_text(encoding="utf-8"))


class TestHelpers(unittest.TestCase):
    def test_matched_renames_groups(self) -> None:
        y = np.array([0, 0, 1, 1, 2, 2])
        self.assertEqual(study.matched(y, np.array([2, 2, 0, 0, 1, 1])).tolist(), y.tolist())

    def test_same_seed_same_data(self) -> None:
        a, b = study.DATA["skewed"](3)[0], study.DATA["skewed"](3)[0]
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue((a[:, 1] >= 0).all())

    def test_group_sizes(self) -> None:
        self.assertEqual(np.bincount(study.DATA["one large, two small"](0)[1]).tolist(), [20, 260, 20])

    def test_certainty_counts_every_row(self) -> None:
        for name, rows in (("round, different width", 6000), ("skewed", 6000), ("breast cancer, full", 569)):
            self.assertEqual(sum(v["rows"] for v in DATA["certainty"][name].values() if isinstance(v, dict)), rows)


class TestFindings(unittest.TestCase):
    def test_starts_matter_on_long_groups(self) -> None:
        s = DATA["starts"]
        self.assertLess(s["kmeans, 1"]["above 0.8"], 6)
        self.assertGreater(s["random_from_data, 30"]["above 0.8"], 17)

    def test_live_start_from_k_means_can_fail(self) -> None:
        X, y = study.DATA["long and tilted"](0)
        many = study.mixture(X, 3, n_init=30, init_params="random_from_data")
        self.assertGreater(study.adjusted_rand_score(y, many.predict(X)), 0.8)
        self.assertGreaterEqual(many.score(X), study.mixture(X, 3, n_init=1).score(X) - 1e-6)

    def test_parameters_of_the_wine_mixture(self) -> None:
        wine = DATA["real_tables"]["wine, standardised"]
        self.assertEqual(wine["full"]["parameters"], 2 + 3 * 13 + 3 * 13 * 14 // 2)
        self.assertGreater(wine["full"]["parameters"], wine["rows"])

    def test_component_shrinks_onto_copies(self) -> None:
        four = study.repeated_rows()["4 components"]
        self.assertEqual(four["rows in it"], 20)
        self.assertLess(four["narrowest standard deviation"], 0.01)


if __name__ == "__main__":
    unittest.main()
