"""Tests for the tracker and the silent dataclass mistakes."""

import json
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pitfalls
from tracker import Config, Run, Tracker, nearest_neighbours


class TestTracker(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "runs.jsonl"

    def test_a_run_is_done_once_and_survives_a_restart(self):
        calls = []

        def experiment(config):
            calls.append(config)
            return 0.5

        Tracker(self.path).run(Config(neighbours=3), experiment)
        again = Tracker(self.path)
        self.assertEqual(again.run(Config(neighbours=3), experiment), Run(Config(neighbours=3), 0.5))
        self.assertEqual(len(calls), 1)
        again.run(Config(neighbours=3, seed=1), experiment)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.path.read_text(encoding="utf-8").splitlines()), 2)

    def test_a_failed_experiment_leaves_no_line(self):
        def broken(config):
            raise RuntimeError

        with self.assertRaises(RuntimeError):
            Tracker(self.path).run(Config(neighbours=3), broken)
        self.assertFalse(self.path.exists())

    def test_line_round_trip(self):
        run = Run(Config(neighbours=5, noise=0.25, seed=7), 0.875)
        self.assertEqual(Run.from_line(run.to_line()), run)

    def test_config_is_checked_frozen_and_keyword_only(self):
        with self.assertRaises(ValueError):
            Config(neighbours=0)
        with self.assertRaises(ValueError):
            replace(Config(neighbours=3), neighbours=0)
        with self.assertRaises(FrozenInstanceError):
            Config(neighbours=3).seed = 1
        with self.assertRaises(TypeError):
            Config(3)

    def test_key_is_stable(self):
        self.assertEqual(Config(neighbours=5).key, Config(neighbours=5, noise=0.3, seed=0).key)
        self.assertEqual(Config(neighbours=5).key, "defc189a")

    def test_summary_groups_by_neighbours(self):
        tracker = Tracker(self.path)
        for seed, value in enumerate((0.5, 0.7)):
            tracker.run(Config(neighbours=3, seed=seed), lambda config, value=value: value)
        mean, low, high = tracker.summary()[3]
        self.assertAlmostEqual(mean, 0.6)
        self.assertEqual((low, high), (0.5, 0.7))

    def test_experiment_is_repeatable(self):
        self.assertEqual(nearest_neighbours(Config(neighbours=1)), 0.89)


class TestPitfalls(unittest.TestCase):
    def test_name_without_annotation_is_shared(self):
        result = pitfalls.missing_annotation()
        self.assertEqual(result["tags of the other run"], ["best"])
        self.assertNotIn("tags", result["repr"])

    def test_json_changes_tuples_and_nested_objects(self):
        flat = pitfalls.json_round_trip()
        self.assertEqual((flat["after"], flat["equal"]), ("[64, 32]", False))
        self.assertEqual(pitfalls.nested_round_trip(), {"settings after": "dict", "equal": False})

    def test_no_type_check_and_no_later_check(self):
        self.assertIn("rate='0.1'", pitfalls.unchecked_types()["accepted"])
        self.assertEqual(pitfalls.no_check_after_creation(), {"score": 90})
        self.assertEqual(pitfalls.frozen_is_shallow(), {"members": ["changed anyway"]})

    def test_hash_changes_but_key_does_not(self):
        result = pitfalls.hash_between_programs()
        self.assertGreater(result["different hash values"], 1)
        self.assertEqual(result["different keys"], 1)

    def test_nan_comparison_changed_in_python_3_13(self):
        self.assertEqual(pitfalls.nan_equality(), sys.version_info < (3, 13))

    def test_slots_are_smaller(self):
        self.assertLess(pitfalls.bytes_each(pitfalls.Slots, 5000), pitfalls.bytes_each(pitfalls.Data, 5000))

    def test_records_serialise(self):
        self.assertEqual(json.loads(json.dumps(pitfalls.as_dict("tree", 0, 0.5)))["seed"], 0)


if __name__ == "__main__":
    unittest.main()
