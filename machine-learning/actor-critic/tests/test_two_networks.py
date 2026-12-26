"""Tests for two_networks.py: the advantage calculation, small training runs and the stored results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import two_networks as study

DATA = json.loads((Path(__file__).resolve().parents[1] / "results" / "two_networks-ubuntu.json").read_text(encoding="utf-8"))
DELTA = torch.tensor([[[1.0, 2.0, 4.0]]])


def test_no_trust_in_later_steps_gives_the_surprise_itself() -> None:
    assert study.advantages(DELTA, torch.zeros_like(DELTA), 0.0).tolist() == DELTA.tolist()


def test_later_surprises_are_added_with_smaller_weights() -> None:
    out = study.advantages(DELTA, torch.zeros_like(DELTA), 0.5)[0, 0].tolist()
    share = 0.99 * 0.5
    assert out == pytest.approx([1 + share * (2 + share * 4), 2 + share * 4, 4])


def test_nothing_is_carried_over_the_end_of_a_trip() -> None:
    ended = torch.tensor([[[0.0, 1.0, 0.0]]])
    assert study.advantages(DELTA, ended, 1.0)[0, 0].tolist() == pytest.approx([1 + 0.99 * 2, 2, 4])


def test_small_runs_are_repeatable() -> None:
    torch.set_num_threads(1)
    for run in (lambda: study.actor_critic(agents=2, worlds=2, budget=5_000), lambda: study.reinforce(agents=2, trips=2, budget=5_000)):
        assert np.array_equal(run()["scores"], run()["scores"])


def test_stored_results() -> None:
    assert DATA["128 steps, ten passes"]["agents at 475 or more"] == 0
    assert DATA["128 steps, ten passes, limited (PPO)"]["agents at 475 or more"] == 20
    assert DATA["trust 0, one step"]["mean at the end"] < DATA["trust 0.95"]["mean at the end"]
