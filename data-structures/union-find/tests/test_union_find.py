"""Tests for the disjoint-set forest in union_find.py.

Run from the example directory, which puts union_find.py, union_find_demo.py
and depth_experiment.py on sys.path:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import pathlib
import random
import unittest
from collections.abc import Callable
from contextlib import redirect_stdout

import depth_experiment
import union_find_demo
from union_find import UnionFind

HERE = pathlib.Path(__file__).resolve().parent

SEED = 20261201
OPERATIONS = 100_000
INVARIANTS_EVERY = 1_000
ELEMENTS = 200
BALANCED_ELEMENTS = 1 << 13

EXPECTED_DEPTH_POLICIES: dict[str, tuple[int, int, float]] = {
    "neither": (49_995_000, 9_999, 4_999.50),
    "compression only": (19_997, 9_999, 2.00),
    "rank only": (9_999, 1, 1.00),
    "both": (9_999, 1, 1.00),
}

EXPECTED_DEPTH_OUTPUT = (
    "10,000 elements, chain unions i with i+1\n"
    "policy            total_hops  max_depth  avg_depth\n"
    "neither             49995000       9999    4999.50\n"
    "compression only       19997       9999       2.00\n"
    "rank only               9999          1       1.00\n"
    "both                    9999          1       1.00\n"
)


def run_main(main: Callable[[], None]) -> str:
    """Capture everything a program's main() prints."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        main()
    return buffer.getvalue()


def depth_of(uf: UnionFind, x: int) -> int:
    """Count the parent links from x to its root without compressing."""
    hops = 0
    while uf.parent[x] != x:
        x = uf.parent[x]
        hops += 1
    return hops


class DemoOutputTest(unittest.TestCase):
    """The demo output, compared byte for byte with tests/expected/ordered.txt."""

    def test_expected_file_is_ascii_lf_and_final_newline(self) -> None:
        data = (HERE / "expected" / "ordered.txt").read_bytes()
        self.assertTrue(data.isascii())
        self.assertNotIn(b"\r", data)
        self.assertTrue(data.endswith(b"\n"))
        self.assertFalse(data.endswith(b"\n\n"))
        self.assertNotIn(b"\n\n", data)
        text = data.decode("ascii")
        for line in text.split("\n")[:-1]:
            self.assertEqual(line, line.rstrip())

    def test_demo_prints_expected_output(self) -> None:
        expected = (HERE / "expected" / "ordered.txt").read_text(encoding="ascii")
        self.assertEqual(run_main(union_find_demo.main), expected)


class InitialStateTest(unittest.TestCase):
    """A new forest is n singletons, and n must be at least 1."""

    def test_six_singletons(self) -> None:
        uf = UnionFind(6)
        self.assertEqual(uf.parent, [0, 1, 2, 3, 4, 5])
        self.assertEqual(uf.rank, [0, 0, 0, 0, 0, 0])
        self.assertEqual(uf.size, [1, 1, 1, 1, 1, 1])
        self.assertEqual(uf.component_count(), 6)
        for x in range(6):
            self.assertEqual(uf.find(x), x)
            self.assertEqual(uf.rank_of(x), 0)
            self.assertEqual(uf.tree_size(x), 1)

    def test_one_element(self) -> None:
        uf = UnionFind(1)
        self.assertEqual(uf.component_count(), 1)
        self.assertEqual(uf.find(0), 0)
        self.assertTrue(uf.connected(0, 0))
        self.assertFalse(uf.union_sets(0, 0))
        self.assertEqual(uf.component_count(), 1)
        self.assertEqual(uf.rank_of(0), 0)
        self.assertEqual(uf.tree_size(0), 1)

    def test_n_must_be_at_least_one(self) -> None:
        for n in (0, -1, -100):
            with self.assertRaises(ValueError):
                UnionFind(n)


class UnionByRankTest(unittest.TestCase):
    """The rank rule: lower rank below higher, equal ranks second under first."""

    def test_equal_ranks_attach_second_under_first_and_raise_the_rank(self) -> None:
        uf = UnionFind(4)
        self.assertTrue(uf.union_sets(0, 1))
        self.assertEqual(uf.find(1), 0)
        self.assertEqual(uf.rank_of(0), 1)
        self.assertEqual(uf.tree_size(0), 2)
        self.assertTrue(uf.union_sets(2, 3))
        self.assertEqual(uf.find(3), 2)
        self.assertEqual(uf.rank_of(2), 1)
        self.assertTrue(uf.union_sets(0, 2))
        self.assertEqual(uf.find(2), 0)
        self.assertEqual(uf.find(3), 0)
        self.assertEqual(uf.rank_of(0), 2)
        self.assertEqual(uf.rank_of(2), 2)
        self.assertEqual(uf.tree_size(0), 4)
        self.assertEqual(uf.component_count(), 1)

    def test_lower_rank_goes_under_higher_rank_without_a_rank_increment(self) -> None:
        uf = UnionFind(3)
        self.assertTrue(uf.union_sets(0, 1))
        self.assertEqual(uf.rank_of(0), 1)
        self.assertTrue(uf.union_sets(2, 0))
        self.assertEqual(uf.find(0), 0)
        self.assertEqual(uf.find(2), 0)
        self.assertEqual(uf.rank_of(0), 1)
        self.assertEqual(uf.tree_size(0), 3)
        self.assertEqual(uf.component_count(), 1)

    def test_the_first_root_keeps_the_larger_rank(self) -> None:
        uf = UnionFind(3)
        self.assertTrue(uf.union_sets(0, 1))
        self.assertEqual(uf.rank_of(0), 1)
        self.assertTrue(uf.union_sets(0, 2))
        self.assertEqual(uf.find(2), 0)
        self.assertEqual(uf.rank_of(0), 1)
        self.assertEqual(uf.tree_size(0), 3)

    def test_the_root_with_the_larger_rank_stays_the_root(self) -> None:
        uf = UnionFind(4)
        uf.union_sets(0, 1)
        uf.union_sets(2, 3)
        uf.union_sets(0, 2)
        self.assertEqual(uf.rank_of(0), 2)
        uf2 = UnionFind(4)
        uf2.union_sets(0, 1)
        uf2.union_sets(2, 3)
        uf2.union_sets(2, 0)
        self.assertEqual(uf2.rank_of(2), 2)
        self.assertEqual(uf2.find(0), 2)


class RepeatedUnionTest(unittest.TestCase):
    """An already connected pair reports False and changes nothing."""

    def test_union_of_connected_elements_does_not_decrement_the_count(self) -> None:
        uf = UnionFind(4)
        uf.union_sets(0, 1)
        uf.union_sets(2, 3)
        uf.union_sets(0, 2)
        rank_before = uf.rank_of(0)
        size_before = uf.tree_size(0)
        self.assertFalse(uf.union_sets(0, 3))
        self.assertFalse(uf.union_sets(3, 1))
        self.assertFalse(uf.union_sets(2, 2))
        self.assertEqual(uf.component_count(), 1)
        self.assertEqual(uf.rank_of(0), rank_before)
        self.assertEqual(uf.tree_size(0), size_before)

    def test_every_repeat_of_a_chain_keeps_the_count_after_the_first(self) -> None:
        uf = UnionFind(10)
        self.assertTrue(uf.union_sets(0, 1))
        for _ in range(5):
            self.assertFalse(uf.union_sets(0, 1))
        self.assertEqual(uf.component_count(), 9)


class ConnectedTest(unittest.TestCase):
    """connected() agrees with find() and does not merge anything."""

    def test_connected_pairs(self) -> None:
        uf = UnionFind(6)
        uf.union_sets(0, 1)
        uf.union_sets(2, 3)
        uf.union_sets(1, 3)
        self.assertTrue(uf.connected(0, 3))
        self.assertTrue(uf.connected(1, 2))
        self.assertFalse(uf.connected(0, 4))
        self.assertFalse(uf.connected(4, 5))
        self.assertTrue(uf.connected(4, 4))
        self.assertEqual(uf.component_count(), 3)

    def test_connected_to_self(self) -> None:
        uf = UnionFind(3)
        for x in range(3):
            self.assertTrue(uf.connected(x, x))


class ComponentCountTest(unittest.TestCase):
    """The count falls by one per successful union and stops at one."""

    def test_count_follows_the_unions(self) -> None:
        uf = UnionFind(5)
        self.assertEqual(uf.component_count(), 5)
        self.assertTrue(uf.union_sets(0, 1))
        self.assertEqual(uf.component_count(), 4)
        self.assertTrue(uf.union_sets(1, 2))
        self.assertEqual(uf.component_count(), 3)
        self.assertTrue(uf.union_sets(3, 4))
        self.assertEqual(uf.component_count(), 2)
        self.assertFalse(uf.union_sets(0, 2))
        self.assertEqual(uf.component_count(), 2)
        self.assertTrue(uf.union_sets(0, 4))
        self.assertEqual(uf.component_count(), 1)
        for a in range(5):
            for b in range(5):
                self.assertFalse(uf.union_sets(a, b))
        self.assertEqual(uf.component_count(), 1)

    def test_a_full_merge_of_a_hundred_elements(self) -> None:
        uf = UnionFind(100)
        for x in range(1, 100):
            self.assertTrue(uf.union_sets(x - 1, x))
            self.assertEqual(uf.component_count(), 100 - x)
        self.assertEqual(uf.component_count(), 1)
        for x in range(100):
            self.assertEqual(uf.find(x), uf.find(0))
            self.assertEqual(uf.tree_size(x), 100)


class FindAndCompressionTest(unittest.TestCase):
    """find() returns the root and points the whole walked path at it."""

    def test_find_compresses_a_chain_to_the_root(self) -> None:
        uf = UnionFind(5)
        uf.parent = [1, 2, 3, 4, 4]
        self.assertEqual(uf.find(0), 4)
        self.assertEqual(uf.parent, [4, 4, 4, 4, 4])

    def test_find_is_idempotent(self) -> None:
        uf = UnionFind(3)
        uf.parent = [1, 2, 2]
        self.assertEqual(uf.find(0), 2)
        self.assertEqual(uf.find(0), 2)
        uf.parent = [0, 0, 0]
        self.assertEqual(uf.find(1), 0)
        self.assertEqual(uf.parent, [0, 0, 0])

    def test_a_balanced_forest_has_log_depth_and_flattens_on_find(self) -> None:
        n = BALANCED_ELEMENTS
        uf = UnionFind(n)
        step = 1
        while step < n:
            for i in range(0, n, 2 * step):
                self.assertTrue(uf.union_sets(i, i + step))
            step *= 2
        self.assertEqual(uf.component_count(), 1)
        self.assertEqual(uf.rank_of(0), 13)
        self.assertEqual(uf.tree_size(0), n)
        depths = [depth_of(uf, x) for x in range(n)]
        self.assertEqual(max(depths), 13)
        for x in range(n):
            self.assertEqual(uf.find(x), 0)
        self.assertEqual(max(depth_of(uf, x) for x in range(n)), 1)
        self.assertEqual(uf.parent[1:], [0] * (n - 1))


class DiagnosticsTest(unittest.TestCase):
    """rank_of and tree_size follow a non-root to its root."""

    def test_diagnostics_for_roots_and_leaves(self) -> None:
        uf = UnionFind(6)
        uf.union_sets(0, 1)
        uf.union_sets(2, 3)
        uf.union_sets(1, 3)
        self.assertEqual(uf.rank_of(0), 2)
        self.assertEqual(uf.rank_of(3), 2)
        self.assertEqual(uf.rank_of(2), 2)
        self.assertEqual(uf.tree_size(0), 4)
        self.assertEqual(uf.tree_size(3), 4)
        self.assertEqual(uf.tree_size(2), 4)
        self.assertEqual(uf.rank_of(5), 0)
        self.assertEqual(uf.tree_size(5), 1)

    def test_tree_size_of_every_element_after_mixed_unions(self) -> None:
        uf = UnionFind(8)
        uf.union_sets(0, 1)
        uf.union_sets(2, 3)
        uf.union_sets(4, 5)
        uf.union_sets(0, 2)
        uf.union_sets(0, 4)
        self.assertEqual(uf.component_count(), 3)
        for x in range(6):
            self.assertEqual(uf.tree_size(x), 6)
        self.assertEqual(uf.tree_size(6), 1)
        self.assertEqual(uf.tree_size(7), 1)
        self.assertEqual(uf.rank_of(0), 2)


class InvalidIndexTest(unittest.TestCase):
    """Out of range indexes report the documented clean result."""

    def test_out_of_range_calls_change_nothing(self) -> None:
        uf = UnionFind(6)
        parent_before = list(uf.parent)
        rank_before = list(uf.rank)
        size_before = list(uf.size)
        for bad in (-1, -6, 6, 100):
            self.assertEqual(uf.find(bad), -1)
            self.assertEqual(uf.rank_of(bad), -1)
            self.assertEqual(uf.tree_size(bad), -1)
            self.assertFalse(uf.union_sets(bad, 0))
            self.assertFalse(uf.union_sets(0, bad))
            self.assertFalse(uf.connected(bad, 0))
            self.assertFalse(uf.connected(0, bad))
        self.assertEqual(uf.parent, parent_before)
        self.assertEqual(uf.rank, rank_before)
        self.assertEqual(uf.size, size_before)
        self.assertEqual(uf.component_count(), 6)

    def test_negative_index_is_not_read_from_the_end(self) -> None:
        uf = UnionFind(4)
        uf.union_sets(2, 3)
        size_before = uf.tree_size(2)
        self.assertEqual(uf.find(-1), -1)
        self.assertFalse(uf.union_sets(-1, 2))
        self.assertEqual(uf.tree_size(2), size_before)
        self.assertEqual(uf.tree_size(-1), -1)


class RandomDifferentialTest(unittest.TestCase):
    """100,000 random unions against a plain set model."""

    def test_random_unions_match_the_model(self) -> None:
        rng = random.Random(SEED)
        uf = UnionFind(ELEMENTS)
        groups: list[set[int]] = [{x} for x in range(ELEMENTS)]
        components = ELEMENTS
        for step in range(OPERATIONS):
            a = rng.randrange(-2, ELEMENTS + 2)
            b = rng.randrange(-2, ELEMENTS + 2)
            valid = 0 <= a < ELEMENTS and 0 <= b < ELEMENTS
            same = valid and (a == b or groups[a] is groups[b])
            self.assertEqual(uf.connected(a, b), same)
            self.assertEqual(uf.connected(b, a), same)
            self.assertEqual(uf.union_sets(a, b), valid and not same)
            if valid and not same:
                if len(groups[a]) >= len(groups[b]):
                    keep, drop = groups[a], groups[b]
                else:
                    keep, drop = groups[b], groups[a]
                keep.update(drop)
                for element in drop:
                    groups[element] = keep
                components -= 1
            self.assertEqual(uf.component_count(), components)
            if step % INVARIANTS_EVERY == 0:
                self.check_invariants(uf, groups, components)
        self.check_invariants(uf, groups, components)
        self.assertEqual(components, 1)

    def check_invariants(
        self, uf: UnionFind, groups: list[set[int]], components: int
    ) -> None:
        """Check the root, size, rank and component-count invariants."""
        self.assertEqual(uf.component_count(), components)
        self.assertEqual(len({id(group) for group in groups}), components)
        for x in range(ELEMENTS):
            root = uf.find(x)
            self.assertEqual(uf.parent[root], root)
            self.assertEqual(uf.find(root), root)
            self.assertTrue(uf.connected(x, root))
            self.assertEqual(uf.tree_size(x), len(groups[x]))
            self.assertEqual(uf.tree_size(root), len(groups[x]))
            depth = depth_of(uf, x)
            rank = uf.rank_of(x)
            self.assertLessEqual(depth, rank)
            self.assertLessEqual(rank, 7)


class DepthExperimentTest(unittest.TestCase):
    """The depth experiment prints the measured four-policy table."""

    def test_expected_depth_output(self) -> None:
        self.assertEqual(run_main(depth_experiment.main), EXPECTED_DEPTH_OUTPUT)

    def test_each_policy_returns_the_expected_numbers(self) -> None:
        for policy, expected in EXPECTED_DEPTH_POLICIES.items():
            total_hops, max_depth, avg_depth = depth_experiment.run_policy(policy)
            self.assertEqual((total_hops, max_depth), expected[:2], policy)
            self.assertAlmostEqual(avg_depth, expected[2], places=2, msg=policy)

    def test_unknown_policy_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            depth_experiment.run_policy("rank and compression")


if __name__ == "__main__":
    unittest.main()
