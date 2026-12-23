"""Tests for PY08: classes, dataclasses, memory, equality, validation and the tracker."""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import FrozenInstanceError, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tracker_lab as lab

HERE = Path(__file__).resolve().parents[1]
DATA = json.loads((HERE / "results" / "classes-windows.json").read_text(encoding="utf-8"))
HAND = json.loads((HERE / "results" / "hand-windows.json").read_text(encoding="utf-8"))


class TestHand(unittest.TestCase):
    def test_mean_stdev_and_summary(self) -> None:
        self.assertEqual(HAND["scores"], [0.72, 0.74, 0.76])
        self.assertEqual((HAND["mean"], HAND["stdev"]), (0.74, 0.02))
        self.assertEqual(HAND["tracker_summary"], {"linear": {"n": 3, "mean": 0.74, "stdev": 0.02}})
        self.assertEqual(HAND["tracker_best"], "linear")

    def test_equality_and_metadata(self) -> None:
        self.assertTrue(HAND["equal_run"])
        self.assertFalse(HAND["equal_plain"])
        self.assertEqual(HAND["run_repr"], "Run(model='tree', seed=0, score=0.8, metrics={'accuracy': 0.8}, tags=['baseline'])")
        self.assertTrue(HAND["plain_repr_is_default"])
        self.assertEqual(HAND["run_hash"], "unhashable")
        self.assertTrue(HAND["config_frozen"])
        self.assertTrue(HAND["config_hash_equal"])
        self.assertEqual(HAND["config_dict_lookup"], "value")
        self.assertEqual(HAND["factory_tags"], [["added"], []])
        self.assertTrue(HAND["metrics_distinct"])
        self.assertTrue(HAND["slots_no_dict"])

    def test_validation(self) -> None:
        self.assertEqual(HAND["rejected"], [
            {"args": ["", "0", "0.5"], "message": "model must not be empty"},
            {"args": ["tree", "-1", "0.5"], "message": "seed must be non-negative"},
            {"args": ["tree", "0", "1.2"], "message": "score must be between 0 and 1"},
            {"args": ["tree", "0", "0.5", "{'accuracy': 1.5}"], "message": "metric values must be between 0 and 1"},
        ])
        self.assertEqual(HAND["valid"], "Run(model='tree', seed=0, score=0.5, metrics={'accuracy': 0.5}, tags=[])")
        self.assertEqual(HAND["signature"], "(model: 'str', seed: 'int', score: 'float', metrics: 'dict[str, float]' = <factory>, tags: 'list[str]' = <factory>) -> None")


class TestMeasurements(unittest.TestCase):
    def test_memory(self) -> None:
        memory = DATA["memory"]
        self.assertEqual(memory["lean"], {"plain": 96.0, "dataclass": 96.0, "slots": 56.0})
        self.assertEqual(memory["run_empty"], {"plain": 232.0, "dataclass": 232.0, "slots": 192.0})
        self.assertEqual(memory["run_metrics"], {"plain": 352.0, "dataclass": 352.0, "slots": 312.0})
        self.assertEqual(memory["run_full"], {"plain": 368.0, "dataclass": 368.0, "slots": 328.0})
        for shape in ("lean", "run_empty", "run_metrics", "run_full"):
            self.assertEqual(memory[shape]["plain"], memory[shape]["dataclass"])
            self.assertLess(memory[shape]["slots"], memory[shape]["plain"])

    def test_equality_repr_and_config(self) -> None:
        e = DATA["equality"]
        self.assertTrue(e["dataclass_equal"])
        self.assertFalse(e["dataclass_same_object"])
        self.assertFalse(e["plain_equal"])
        self.assertTrue(e["plain_repr_is_default"])
        self.assertEqual(e["run_hash"], "unhashable")
        self.assertEqual(e["dataclass_repr"], "Run(model='tree', seed=0, score=0.8, metrics={'accuracy': 0.8}, tags=['baseline'])")
        c = DATA["config"]
        self.assertTrue(c["frozen"])
        self.assertEqual(c["frozen_error"], "FrozenInstanceError")
        self.assertTrue(c["hash_equal"])
        self.assertEqual(c["dict_lookup"], "value")
        self.assertEqual(c["default_seeds"], [0, 1, 2])

    def test_factory_and_validation(self) -> None:
        f = DATA["factory"]
        self.assertEqual((f["r1_tags"], f["r2_tags"]), (["added"], []))
        self.assertTrue(f["metrics_distinct"])
        self.assertIn("mutable default <class 'list'>", f["mutable_default_error"])
        self.assertIn("use default_factory", f["mutable_default_error"])
        self.assertEqual(len(DATA["validation"]["rejected"]), 4)
        self.assertEqual(DATA["validation"]["accepted"], 1)

    def test_details(self) -> None:
        d = DATA["details"]
        self.assertEqual(d["fields"], ["model", "seed", "score", "metrics", "tags"])
        self.assertFalse(d["slots_has_dict"])
        self.assertEqual(d["slots_extra"], "AttributeError")
        self.assertTrue(d["asdict_roundtrip"])
        self.assertEqual(d["shared_class_tags_after_append"], ["run-1"])
        self.assertTrue(d["shared_class_is_same_list"])
        self.assertIn("metrics: 'dict[str, float]' = <factory>", d["signature"])

    def test_tracker(self) -> None:
        t = DATA["tracker"]
        self.assertEqual((t["name"], t["run_count"]), ("small benchmark", 9))
        self.assertEqual(t["summary"], {"forest": {"n": 3, "mean": 0.88, "stdev": 0.02}, "linear": {"n": 3, "mean": 0.74, "stdev": 0.02}, "tree": {"n": 3, "mean": 0.82, "stdev": 0.02}})
        self.assertEqual(t["best"], {"model": "forest", "seed": 2, "score": 0.9})
        self.assertEqual((t["filter_085"], t["filter_models"]), (3, ["forest"]))
        self.assertTrue(t["roundtrip_equal"])
        self.assertEqual((t["restored_run_count"], t["json_chars"]), (9, 927))

    def test_hand_constants(self) -> None:
        self.assertEqual(DATA["hand"], {"scores": [0.72, 0.74, 0.76], "mean": 0.74, "stdev": 0.02})
        self.assertEqual(DATA["settings"]["objects"], 20000)
        self.assertEqual(DATA["settings"]["repeat"], 3)
        self.assertEqual(DATA["settings"]["seed_count"], 3)


class TestComputation(unittest.TestCase):
    def test_live_tracker(self) -> None:
        tracker = lab.make_tracker()
        self.assertEqual(tracker.summary()["linear"], {"n": 3, "mean": 0.74, "stdev": 0.02})
        self.assertEqual(tracker.summary()["tree"]["mean"], 0.82)
        self.assertEqual(tracker.summary()["forest"]["mean"], 0.88)
        best = tracker.best()
        self.assertEqual((best.model, best.seed, best.score), ("forest", 2, 0.9))
        self.assertEqual(len(tracker.filter(0.85)), 3)
        self.assertEqual(lab.Tracker.from_json(tracker.to_json()), tracker)
        self.assertTrue(lab.Run("tree", 0, 0.8) == lab.Run("tree", 0, 0.8))
        self.assertFalse(lab.PlainRun("tree", 0, 0.8) == lab.PlainRun("tree", 0, 0.8))
        self.assertEqual(lab.Config("tree"), lab.Config("tree", 0.1, (0, 1, 2)))
        with self.assertRaises(FrozenInstanceError):
            lab.Config("tree").model = "other"
        self.assertEqual(sorted(f.name for f in fields(lab.Run)), ["metrics", "model", "score", "seed", "tags"])


if __name__ == "__main__":
    unittest.main()
