"""Compare two reinforcement learning algorithms from one final score per training run."""

import math
import random

# Average steps on the pole after training, ten runs each. 500 is the maximum.
A = [500, 500, 500, 500, 500, 500, 500, 500, 500, 500]
C = [24, 288, 500, 136, 120, 500, 238, 500, 500, 183]
SOLVED = 475


def mean(values):
    return sum(values) / len(values)


def success_interval(scores, z=1.96):
    """95% Wilson interval for the share of successful runs."""
    n = len(scores)
    p = sum(score >= SOLVED for score in scores) / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def permutation_test(a, b, shuffles=20_000, seed=0):
    """If the two names meant nothing, how often would the gap be at least this large?"""
    rng = random.Random(seed)
    gap, scores = abs(mean(a) - mean(b)), a + b
    hits = 0
    for _ in range(shuffles):
        rng.shuffle(scores)
        hits += abs(mean(scores[: len(a)]) - mean(scores[len(a) :])) >= gap - 1e-9
    return (hits + 1) / (shuffles + 1)


if __name__ == "__main__":
    for name, scores in (("A", A), ("C", C)):
        low, high = success_interval(scores)
        solved = sum(score >= SOLVED for score in scores)
        print(f"{name}: mean {mean(scores):.0f}, worst {min(scores)}, solved {solved} of {len(scores)} (95% interval {low:.0%} to {high:.0%})")
    print(f"gap {mean(A) - mean(C):.0f} steps, p = {permutation_test(A, C):.3f}")
