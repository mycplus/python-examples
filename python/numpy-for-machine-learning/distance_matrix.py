"""Three ways to compute a distance matrix, timed on one machine.

The same data and the same arithmetic, written three ways: explicit Python
loops, a broadcast NumPy expression, and a matrix-multiply form. The article
uses the measured times, so the numbers are printed and saved rather than
described.
"""

from __future__ import annotations

import gc
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

SEED = 0
ROWS_A = 600
ROWS_B = 400
FEATURES = 16
REPEATS = 5
RESULTS = Path(__file__).resolve().parent / "results"


def make_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    return rng.normal(size=(ROWS_A, FEATURES)), rng.normal(size=(ROWS_B, FEATURES))


def python_loops(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty((a.shape[0], b.shape[0]))
    for i in range(a.shape[0]):
        for j in range(b.shape[0]):
            total = 0.0
            for k in range(a.shape[1]):
                diff = a[i, k] - b[j, k]
                total += diff * diff
            out[i, j] = math.sqrt(total)
    return out


def numpy_broadcast(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    difference = a[:, None, :] - b[None, :, :]
    return np.sqrt((difference * difference).sum(axis=-1))


def numpy_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    squared = (a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1)[None, :] - 2.0 * (a @ b.T)
    return np.sqrt(np.maximum(squared, 0.0))


def timed(function, a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    gc.disable()
    try:
        function(a[:2], b[:2])  # warm up
        samples = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            function(a, b)
            samples.append((time.perf_counter() - start) * 1000.0)
    finally:
        gc.enable()
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples": samples,
    }


def main() -> None:
    a, b = make_data()
    implementations = {
        "python loops": lambda x, y: python_loops(x, y),
        "numpy broadcast": numpy_broadcast,
        "numpy matmul": numpy_matmul,
    }

    reference = python_loops(a[:20], b[:20])
    for name, function in implementations.items():
        if name == "python loops":
            continue
        candidate = function(a[:20], b[:20])
        assert np.allclose(candidate, reference, atol=1e-10), f"{name} disagrees"

    results = {name: timed(function, a, b) for name, function in implementations.items()}
    baseline = results["python loops"]["median_ms"]

    print(f"distance matrix: {ROWS_A} x {ROWS_B} points, {FEATURES} features, float64")
    print(f"machine: {ROWS_A * ROWS_B * FEATURES:,} squared differences per run, "
          f"{REPEATS} timed runs after one warm-up")
    print()
    print("implementation     median ms   min      max      speedup")
    for name, result in results.items():
        speedup = baseline / result["median_ms"]
        print(f"{name:<18} {result['median_ms']:>9.2f}   {result['min_ms']:>7.2f}  "
              f"{result['max_ms']:>7.2f}   {speedup:>5.1f}x")

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "rows_a": ROWS_A,
        "rows_b": ROWS_B,
        "features": FEATURES,
        "repeats": REPEATS,
        "results": results,
    }
    out = RESULTS / "distance_timing.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print()
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
