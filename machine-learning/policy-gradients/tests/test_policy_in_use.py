"""Tests for policy_in_use.py: the corridor, the noise of a baseline, small training runs and the stored results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import policy_in_use as study

DATA = json.loads((Path(__file__).resolve().parents[1] / "results" / "policy_in_use-ubuntu.json").read_text(encoding="utf-8"))


def test_corridor_formula_matches_a_simulation() -> None:
    rng = np.random.default_rng(1)
    for p in (0.3, 0.586):
        square, moves = np.zeros(20_000, int), np.zeros(20_000)
        while (square < 3).any():
            going = square < 3
            forward = (rng.random(20_000) < p) != (square == 1)
            square = np.where(going, np.maximum(square + np.where(forward, 1, -1), 0), square)
            moves += going
        assert moves.mean() == pytest.approx(study.corridor_moves(p), rel=0.03)


def test_corridor_agents_move_towards_the_best_mix() -> None:
    history = study.corridor(agents=20, updates=60)
    assert history[-1].mean() > history[0].mean() + 0.1


def test_noise_is_lowest_below_the_average_reward() -> None:
    assert study.noise(0) == pytest.approx(0.039936)
    assert study.noise(0.48) == pytest.approx(0.021504)
    assert min(np.arange(0, 1, 0.01), key=study.noise) == pytest.approx(0.32)


def test_small_run_is_repeatable() -> None:
    torch.set_num_threads(1)
    a, b = (study.reinforce(agents=2, trips=2, updates=5)["scores"] for _ in range(2))
    assert np.array_equal(a, b)


def test_any_force_stays_within_ten_newtons() -> None:
    torch.set_num_threads(1)
    run = study.reinforce(any_force=True, agents=2, trips=2, updates=5)
    assert all(abs(row[0]) <= 10 for row in run["pushes"])


def test_stored_results() -> None:
    assert DATA["whole trip, no baseline"]["agents at 475 or more"] < 5
    assert DATA["later rewards, baseline"]["agents at 475 or more"] >= 18
    assert DATA["any force"]["average force"] < 2
    assert DATA["corridor"]["best chance of going right"] == 0.586
