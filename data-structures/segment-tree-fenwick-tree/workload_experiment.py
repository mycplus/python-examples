"""The mixed workload experiment: prefix array, Fenwick tree and segment tree.

The C++ version builds 100,000 values and runs 20,000 operations.  This Python
version runs the same experiment at 10,000 values and 5,000 operations, which
keeps one run practical in CPython; the generator, the operation pattern and
the table are identical, and the article reports both scales.

The data comes from a 64-bit xorshift generator seeded with 88172645463325252,
the generator and seed the C++ experiment uses.  The first N draws become the
values in 1 to 1000.  Every operation then takes two draws: an update draws its
index and its delta, and a query draws two indexes, which are sorted into an
inclusive range.  Every tenth operation is an update, so the 5,000 operations
are 500 updates and 4,500 range sums.

Each structure starts from a fresh copy of the same values and replays the same
operations, and every query adds its result to a checksum.  All three
checksums must agree.  The build is timed once and the whole workload is timed
once per structure with time.perf_counter, a monotonic clock.  The timings are
one run on one machine and are indicative; the checksums are exact.

Run:  python3 workload_experiment.py
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import NamedTuple

from range_sum import Fenwick, PrefixArray, SegmentTree

SEED = 88172645463325252
N = 10_000
M = 5_000
UPDATES = M // 10
QUERIES = M - UPDATES
VALUE_MIN = 1
VALUE_MAX = 1000
MASK = (1 << 64) - 1

RangeSum = PrefixArray | Fenwick | SegmentTree


class XorShift64:
    """The 64-bit xorshift generator shared with the C++ experiment."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK

    def next_u64(self) -> int:
        """Return the next unsigned 64-bit value and advance the state."""
        x = self.state
        x ^= (x << 13) & MASK
        x ^= x >> 7
        x ^= (x << 17) & MASK
        self.state = x
        return x


class Result(NamedTuple):
    """One row of the workload table."""

    name: str
    build_ms: float
    workload_ms: float
    ops_per_second: int
    checksum: int


def build_values(generator: XorShift64) -> list[int]:
    """Draw the N data values in 1 to 1000, one draw each."""
    return [generator.next_u64() % VALUE_MAX + VALUE_MIN for _ in range(N)]


def workload_generator() -> XorShift64:
    """Return a generator positioned at the first workload draw.

    The build consumed the first N draws, so the stream continues exactly where
    the C++ program continues it.  Every structure run restarts from this same
    position, so all three replay the same operations.
    """
    generator = XorShift64(SEED)
    for _ in range(N):
        generator.next_u64()
    return generator


def run_workload(structure: RangeSum, generator: XorShift64) -> int:
    """Apply the M operations and return the checksum of the query results."""
    checksum = 0
    for step in range(M):
        if step % 10 == 0:
            index = generator.next_u64() % N
            delta = generator.next_u64() % VALUE_MAX + VALUE_MIN
            structure.add(index, delta)
        else:
            left = generator.next_u64() % N
            right = generator.next_u64() % N
            if left > right:
                left, right = right, left
            checksum += structure.sum(left, right)
    return checksum


def measure(name: str, build: Callable[[], RangeSum]) -> Result:
    """Time one build and one workload run of one structure."""
    started = time.perf_counter()
    structure = build()
    build_ms = (time.perf_counter() - started) * 1000.0

    generator = workload_generator()
    started = time.perf_counter()
    checksum = run_workload(structure, generator)
    workload_ms = (time.perf_counter() - started) * 1000.0

    ops_per_second = int(M / (workload_ms / 1000.0))
    return Result(name, build_ms, workload_ms, ops_per_second, checksum)


def main() -> None:
    values = build_values(XorShift64(SEED))
    rows = (
        measure("prefix rebuild", lambda: PrefixArray(values)),
        measure("Fenwick", lambda: Fenwick(values)),
        measure("segment tree", lambda: SegmentTree(values)),
    )

    checksums = {row.checksum for row in rows}
    if len(checksums) != 1:
        raise SystemExit(f"the three checksums disagree: {sorted(checksums)}")

    print(f"mixed workload: N={N} M={M} updates={UPDATES} queries={QUERIES}")
    print("structure        build_ms  workload_ms  ops_per_second  checksum")
    for row in rows:
        print(
            f"{row.name:<17}{row.build_ms:<10.3f}{row.workload_ms:<13.3f}"
            f"{row.ops_per_second:<16}{row.checksum}"
        )


if __name__ == "__main__":
    main()
