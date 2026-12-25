"""Tests for cartpole_study.py: the physics, small training runs and the stored results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import cartpole_study as study

DATA = json.loads((Path(__file__).resolve().parents[1] / "results" / "cartpole_study-ubuntu.json").read_text(encoding="utf-8"))


def test_first_step_by_hand() -> None:
    """Upright and at rest, pushed right: 10 / 1.1 is the push, and the pole turns the other way."""
    after, fell = study.move(np.zeros((1, 4)), np.array([1]))
    turn = -(10 / 1.1) / (0.5 * (4 / 3 - 0.1 / 1.1))
    pull = 10 / 1.1 - 0.05 * turn / 1.1
    assert after[0] == pytest.approx([0, 0.02 * pull, 0, 0.02 * turn])
    assert not fell[0]


def test_falls_at_twelve_degrees_and_at_the_end_of_the_track() -> None:
    states = np.array([[0, 0, np.deg2rad(13), 0], [2.41, 0, 0, 0], [0, 0, np.deg2rad(5), 0]])
    assert study.move(states, np.array([1, 1, 1]))[1].tolist() == [True, True, False]


def test_agents_do_not_share_weights() -> None:
    net = study.networks(3, seed=1)
    x = torch.ones(3, 1, 4)
    before = study.values(net, x).detach().clone()
    with torch.no_grad():
        net[0][1] += 1
    change = (study.values(net, x) - before).abs().sum(dim=(1, 2))
    assert change[0] == 0 and change[1] > 0 and change[2] == 0


def test_small_run_is_repeatable() -> None:
    torch.set_num_threads(1)
    a, b = (study.dqn(agents=2, steps=300, warmup=100, check=150)["scores"] for _ in range(2))
    assert np.array_equal(a, b)


def test_values_run_away_without_a_target_network() -> None:
    torch.set_num_threads(1)
    run = study.dqn(target_net=False, agents=3, steps=2_000, warmup=200, check=1_000)
    assert run["believed"][-1].min() > 1_000


def test_stored_results() -> None:
    full, bare = DATA["dqn"], DATA["no target network"]
    assert full["kept"]["mean"] > 450 and full["last"]["mean"] < 200
    assert full["agents that reached 475 at some check"] >= 17
    assert bare["last"]["mean"] == 9 and bare["mean value the network believes at each check"][-1] > 1e6
    assert DATA["no replay"]["kept"]["mean"] < full["kept"]["mean"]
