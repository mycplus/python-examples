"""Tests for the three range-sum structures in range_sum.py.

Run from the example directory, which puts range_sum.py, range_sum_demo.py
and workload_experiment.py on sys.path:

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import pathlib
import random
import re
import unittest
from collections.abc import Callable, Sequence
from contextlib import redirect_stdout

import range_sum_demo
import workload_experiment
from range_sum import Fenwick, PrefixArray, SegmentTree

HERE = pathlib.Path(__file__).resolve().parent

SEED = 20261202
OPERATIONS = 10_000
ELEMENTS = 257

EXPECTED_FIRST_VALUES = [513, 516, 313, 854, 307]
EXPECTED_LAST_VALUE = 606
EXPECTED_CHECKSUM = 7_906_140_745

EXPECTED_TABLE_HEADER = "structure        build_ms  workload_ms  ops_per_second  checksum"
TABLE_ROW = re.compile(
    r"^(prefix rebuild|Fenwick|segment tree)\s+(\d+\.\d{3})\s+(\d+\.\d{3})"
    r"\s+(\d+)\s+(\d+)$"
)


def run_main(main: Callable[[], None]) -> str:
    """Capture everything a program's main() prints."""
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        main()
    return buffer.getvalue()


def build_structures(values: Sequence[int]) -> tuple[PrefixArray, Fenwick, SegmentTree]:
    """Build one of each structure over the same values."""
    return (PrefixArray(values), Fenwick(values), SegmentTree(values))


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
        self.assertEqual(run_main(range_sum_demo.main), expected)


class PrefixArrayTest(unittest.TestCase):
    """The prefix array rebuilds its suffix on every update."""

    def test_prefix_sums_for_one_to_eight(self) -> None:
        prefix = PrefixArray([1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(prefix.prefix, [0, 1, 3, 6, 10, 15, 21, 28, 36])
        self.assertEqual(prefix.sum(0, 0), 1)
        self.assertEqual(prefix.sum(0, 4), 15)
        self.assertEqual(prefix.sum(2, 5), 18)
        self.assertEqual(prefix.sum(3, 7), 30)
        self.assertEqual(prefix.total(), 36)

    def test_add_rebuilds_the_suffix(self) -> None:
        prefix = PrefixArray([1, 2, 3, 4, 5, 6, 7, 8])
        prefix.add(2, 10)
        self.assertEqual(prefix.values[2], 13)
        self.assertEqual(prefix.sum(0, 1), 3)
        self.assertEqual(prefix.sum(0, 4), 25)
        self.assertEqual(prefix.sum(2, 2), 13)
        self.assertEqual(prefix.total(), 46)

    def test_build_replaces_the_contents(self) -> None:
        prefix = PrefixArray([1, 2, 3])
        prefix.build([5, 5, 5, 5])
        self.assertEqual(prefix.n, 4)
        self.assertEqual(prefix.total(), 20)
        self.assertEqual(prefix.sum(1, 2), 10)

    def test_empty_values_raise(self) -> None:
        with self.assertRaises(ValueError):
            PrefixArray([])


class FenwickTest(unittest.TestCase):
    """The Fenwick tree keeps one extra slot and the low-bit layout."""

    def test_tree_layout_for_one_to_eight(self) -> None:
        fenwick = Fenwick([1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(len(fenwick.tree), 9)
        self.assertEqual(fenwick.tree[0], 0)
        self.assertEqual(fenwick.tree, [0, 1, 3, 3, 10, 5, 11, 7, 36])

    def test_sums_for_one_to_eight(self) -> None:
        fenwick = Fenwick([1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(fenwick.sum(0, 0), 1)
        self.assertEqual(fenwick.sum(0, 4), 15)
        self.assertEqual(fenwick.sum(2, 5), 18)
        self.assertEqual(fenwick.sum(3, 7), 30)
        self.assertEqual(fenwick.total(), 36)

    def test_add_walks_up_the_tree(self) -> None:
        fenwick = Fenwick([1, 2, 3, 4, 5, 6, 7, 8])
        fenwick.add(2, 10)
        self.assertEqual(fenwick.sum(0, 1), 3)
        self.assertEqual(fenwick.sum(0, 4), 25)
        self.assertEqual(fenwick.sum(2, 2), 13)
        self.assertEqual(fenwick.sum(6, 7), 15)
        self.assertEqual(fenwick.total(), 46)

    def test_build_replaces_the_contents(self) -> None:
        fenwick = Fenwick([1, 2, 3])
        fenwick.build([5, 5, 5, 5])
        self.assertEqual(fenwick.n, 4)
        self.assertEqual(len(fenwick.tree), 5)
        self.assertEqual(fenwick.total(), 20)

    def test_empty_values_raise(self) -> None:
        with self.assertRaises(ValueError):
            Fenwick([])


class SegmentTreeTest(unittest.TestCase):
    """The segment tree pads the leaves to a power of two."""

    def test_tree_layout_for_one_to_eight(self) -> None:
        segment = SegmentTree([1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(segment.leaves, 8)
        self.assertEqual(len(segment.tree), 16)
        self.assertEqual(segment.tree[1], 36)
        self.assertEqual(segment.tree[2], 10)
        self.assertEqual(segment.tree[3], 26)
        self.assertEqual(segment.tree[8:16], [1, 2, 3, 4, 5, 6, 7, 8])

    def test_padding_leaves_are_zero(self) -> None:
        segment = SegmentTree([1, 2, 3, 4, 5])
        self.assertEqual(segment.leaves, 8)
        self.assertEqual(segment.tree[13:16], [0, 0, 0])
        self.assertEqual(segment.total(), 15)

    def test_height_for_leaf_counts(self) -> None:
        for n, height in ((1, 0), (2, 1), (3, 2), (4, 2), (8, 3), (9, 4), (10_000, 14)):
            with self.subTest(n=n):
                self.assertEqual(SegmentTree(list(range(n))).height(), height)

    def test_sums_for_one_to_eight(self) -> None:
        segment = SegmentTree([1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(segment.sum(0, 0), 1)
        self.assertEqual(segment.sum(0, 4), 15)
        self.assertEqual(segment.sum(2, 5), 18)
        self.assertEqual(segment.sum(3, 7), 30)
        self.assertEqual(segment.sum(7, 7), 8)
        self.assertEqual(segment.total(), 36)

    def test_add_walks_to_the_root(self) -> None:
        segment = SegmentTree([1, 2, 3, 4, 5, 6, 7, 8])
        segment.add(2, 10)
        self.assertEqual(segment.sum(0, 1), 3)
        self.assertEqual(segment.sum(0, 4), 25)
        self.assertEqual(segment.sum(2, 2), 13)
        self.assertEqual(segment.total(), 46)

    def test_build_replaces_the_contents(self) -> None:
        segment = SegmentTree([1, 2, 3])
        segment.build([5, 5, 5, 5])
        self.assertEqual(segment.n, 4)
        self.assertEqual(segment.leaves, 4)
        self.assertEqual(segment.total(), 20)

    def test_empty_values_raise(self) -> None:
        with self.assertRaises(ValueError):
            SegmentTree([])


class InvalidIndexTest(unittest.TestCase):
    """An index or range outside the values raises IndexError and changes nothing."""

    def test_out_of_range_calls_raise(self) -> None:
        for structure in build_structures([1, 2, 3, 4]):
            with self.assertRaises(IndexError):
                structure.add(-1, 5)
            with self.assertRaises(IndexError):
                structure.add(4, 5)
            with self.assertRaises(IndexError):
                structure.sum(-1, 0)
            with self.assertRaises(IndexError):
                structure.sum(0, 4)
            with self.assertRaises(IndexError):
                structure.sum(3, 1)
            self.assertEqual(structure.total(), 10)

    def test_a_failed_call_leaves_the_structure_unchanged(self) -> None:
        structures = build_structures([1, 2, 3, 4])
        with self.assertRaises(IndexError):
            structures[0].add(-1, 5)
        self.assertEqual(structures[0].total(), 10)
        with self.assertRaises(IndexError):
            structures[1].sum(2, 9)
        self.assertEqual(structures[1].sum(0, 3), 10)
        with self.assertRaises(IndexError):
            structures[2].add(9, 5)
        self.assertEqual(structures[2].total(), 10)


class RandomDifferentialTest(unittest.TestCase):
    """Every operation agrees with a plain list of the same values."""

    def test_random_operations_match_a_plain_list(self) -> None:
        rng = random.Random(SEED)
        values = [rng.randrange(-1000, 1001) for _ in range(ELEMENTS)]
        structures = build_structures(values)
        plain = list(values)
        for step in range(OPERATIONS):
            if step % 4 == 0:
                index = rng.randrange(ELEMENTS)
                delta = rng.randrange(-1000, 1001)
                plain[index] += delta
                for structure in structures:
                    structure.add(index, delta)
            else:
                left = rng.randrange(ELEMENTS)
                right = rng.randrange(left, ELEMENTS)
                expected = sum(plain[left : right + 1])
                for structure in structures:
                    self.assertEqual(structure.sum(left, right), expected)
        expected_total = sum(plain)
        for structure in structures:
            self.assertEqual(structure.total(), expected_total)


class WorkloadExperimentTest(unittest.TestCase):
    """The experiment's stream, checksum and table are fixed."""

    def test_the_scale_is_the_python_scale(self) -> None:
        self.assertEqual(workload_experiment.N, 10_000)
        self.assertEqual(workload_experiment.M, 5_000)
        self.assertEqual(workload_experiment.UPDATES, 500)
        self.assertEqual(workload_experiment.QUERIES, 4_500)

    def test_build_values_come_from_the_seeded_generator(self) -> None:
        values = workload_experiment.build_values(
            workload_experiment.XorShift64(workload_experiment.SEED)
        )
        self.assertEqual(len(values), workload_experiment.N)
        self.assertEqual(values[:5], EXPECTED_FIRST_VALUES)
        self.assertEqual(values[-1], EXPECTED_LAST_VALUE)
        self.assertEqual(min(values), 1)
        self.assertEqual(max(values), 1000)

    def test_workload_stream_starts_where_the_build_stopped(self) -> None:
        generator = workload_experiment.workload_generator()
        index = generator.next_u64() % workload_experiment.N
        delta = (
            generator.next_u64() % workload_experiment.VALUE_MAX
            + workload_experiment.VALUE_MIN
        )
        self.assertEqual((index, delta), (7768, 2))
        left = generator.next_u64() % workload_experiment.N
        right = generator.next_u64() % workload_experiment.N
        self.assertEqual((min(left, right), max(left, right)), (3312, 3791))

    def test_all_three_structures_report_the_expected_checksum(self) -> None:
        values = workload_experiment.build_values(
            workload_experiment.XorShift64(workload_experiment.SEED)
        )
        for structure in build_structures(values):
            checksum = workload_experiment.run_workload(
                structure, workload_experiment.workload_generator()
            )
            self.assertEqual(checksum, EXPECTED_CHECKSUM)

    def test_table_shape_and_checksums(self) -> None:
        lines = run_main(workload_experiment.main).splitlines()
        self.assertEqual(len(lines), 5)
        self.assertEqual(
            lines[0], "mixed workload: N=10000 M=5000 updates=500 queries=4500"
        )
        self.assertEqual(lines[1], EXPECTED_TABLE_HEADER)
        names = []
        for line in lines[2:]:
            match = TABLE_ROW.match(line)
            self.assertIsNotNone(match, line)
            assert match is not None
            names.append(match.group(1))
            self.assertGreaterEqual(float(match.group(2)), 0.0)
            self.assertGreater(float(match.group(3)), 0.0)
            self.assertGreater(int(match.group(4)), 0)
            self.assertEqual(int(match.group(5)), EXPECTED_CHECKSUM)
        self.assertEqual(names, ["prefix rebuild", "Fenwick", "segment tree"])


if __name__ == "__main__":
    unittest.main()
