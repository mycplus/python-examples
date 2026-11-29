"""Tests for the environment check script."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_env import PINNED, first_model, mismatches, versions


class TestVersions(unittest.TestCase):
    def test_reports_every_pinned_package(self) -> None:
        installed = versions()
        self.assertEqual(set(installed), set(PINNED))

    def test_versions_look_like_versions(self) -> None:
        for version in versions().values():
            self.assertRegex(version, r"^\d+\.\d+")

    def test_mismatch_detected(self) -> None:
        installed = dict.fromkeys(PINNED, "0.0.1")
        self.assertEqual(len(mismatches(installed)), len(PINNED))

    def test_match_reports_nothing(self) -> None:
        self.assertEqual(mismatches(dict(PINNED)), [])

    def test_missing_package_is_reported(self) -> None:
        installed = dict(PINNED)
        installed.pop("numpy")
        lines = mismatches(installed)
        self.assertEqual(len(lines), 1)
        self.assertIn("not installed", lines[0])


class TestModel(unittest.TestCase):
    def test_known_accuracy(self) -> None:
        self.assertAlmostEqual(first_model(), 0.9737, places=4)

    def test_deterministic(self) -> None:
        self.assertEqual(first_model(), first_model())


if __name__ == "__main__":
    unittest.main()
