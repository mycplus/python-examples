"""Tests for the container helpers, the seeded log and the hand-checked case."""

from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import containers
import hand_check


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.log = containers.build_log()
        cls.ids = cls.log["ids"]
        cls.events = cls.log["events"]
        cls.regions = cls.log["regions"]

    def test_log_is_seeded(self) -> None:
        self.assertEqual(len(self.ids), 200_000)
        self.assertEqual(self.ids[:5], [25247, 49673, 27562, 2653, 16968])
        self.assertEqual(len(set(self.ids)), 49130)

    def test_membership_agrees(self) -> None:
        rows = self.ids[:5000]
        queries = containers.make_queries()[:200]
        expected = containers.membership_hits(rows, queries)
        self.assertEqual(containers.membership_hits(set(rows), queries), expected)
        self.assertEqual(containers.membership_hits(dict.fromkeys(rows), queries), expected)

    def test_unique_order(self) -> None:
        ordered = containers.unique_in_order(self.ids)
        first_seen = []
        seen = set()
        for value in self.ids:
            if value not in seen:
                seen.add(value)
                first_seen.append(value)
        self.assertEqual(ordered, first_seen)
        self.assertEqual(len(ordered), 49130)
        self.assertEqual(ordered[:5], self.ids[:5])

    def test_counter_matches_manual(self) -> None:
        counts = Counter(self.events)
        self.assertEqual(counts, containers.count_manual(self.events))
        self.assertEqual(counts.most_common(3), [("cart", 25212), ("logout", 25197), ("search", 25130)])

    def test_tuple_and_string_keys_agree(self) -> None:
        pairs = containers.pair_counts(self.regions, self.events)
        strings = containers.string_pair_counts(self.regions, self.events)
        joined = {f"{region}|{event}": count for (region, event), count in pairs.items()}
        self.assertEqual(joined, dict(strings))
        self.assertEqual(sum(pairs.values()), 200_000)
        self.assertEqual(pairs.most_common(1)[0], (("west", "logout"), 4285))

    def test_grouping(self) -> None:
        grouped = containers.group_events(self.regions, self.events)
        self.assertEqual(len(grouped), 6)
        self.assertEqual(sum(len(items) for items in grouped.values()), 200_000)
        self.assertEqual(len(grouped["north"]), 33583)

    def test_container_sizes(self) -> None:
        ids = self.ids
        smallest = {"list": sys.getsizeof(ids), "tuple": sys.getsizeof(tuple(ids))}
        unique = set(ids)
        mapping = dict.fromkeys(ids)
        self.assertLess(smallest["list"], sys.getsizeof(mapping))
        self.assertLess(sys.getsizeof(unique), sys.getsizeof(mapping))
        self.assertGreater(sys.getsizeof(mapping), 2_000_000)


class TestHand(unittest.TestCase):
    def test_tiny_unique_and_membership(self) -> None:
        ordered = containers.unique_in_order(hand_check.TINY_IDS)
        expected = [query in hand_check.TINY_IDS for query in hand_check.QUERIES]
        self.assertEqual(ordered, [1, 2, 3])
        self.assertEqual(expected, [True, False, True, False])
        self.assertEqual(containers.membership_hits(set(hand_check.TINY_IDS), hand_check.QUERIES), sum(expected))
        self.assertEqual(
            containers.membership_hits(dict.fromkeys(hand_check.TINY_IDS), hand_check.QUERIES), sum(expected)
        )

    def test_tiny_counts_and_pairs(self) -> None:
        counts = Counter(hand_check.TINY_EVENTS)
        self.assertEqual(dict(sorted(counts.items())), {"buy": 3, "view": 3})
        self.assertEqual(containers.count_manual(hand_check.TINY_EVENTS), dict(counts))
        pairs = containers.pair_counts(hand_check.TINY_REGIONS, hand_check.TINY_EVENTS)
        self.assertEqual(
            {f"{region}|{event}": count for (region, event), count in pairs.items()},
            {"north|buy": 2, "north|view": 1, "south|buy": 1, "south|view": 2},
        )
        self.assertEqual(sum(pairs.values()), 6)


if __name__ == "__main__":
    unittest.main()
