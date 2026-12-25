"""Tests for cliff_study.py: exact routes, the vectorised trainers and the stored results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import cliff_study as study

DATA = json.loads((Path(__file__).resolve().parents[1] / "results" / "cliff_study-ubuntu.json").read_text(encoding="utf-8"))


def test_best_route_depends_on_exploration() -> None:
    exact = study.exact_routes()
    assert exact == DATA["exact"]
    assert [exact[e]["moves"] for e in ("0.0", "0.1", "0.2")] == [13, 15, 17]


def test_expected_score_matches_simulation() -> None:
    policy = study.best_values(0.1).argmax(axis=1)
    rng = np.random.default_rng(0)
    total = 0.0
    for _ in range(4000):
        s = study.START
        while s != study.GOAL:
            a = int(rng.integers(4)) if rng.random() < 0.1 else int(policy[s])
            total += study.REWARD[s, a]
            s = int(study.NEXT[s, a])
    assert total / 4000 == pytest.approx(study.expected_score(policy, 0.1), abs=1.5)


def test_route_reports_loops() -> None:
    assert study.route(np.full(study.N, 3)) is None
    assert len(study.route(study.best_values(0.0).argmax(axis=1))) - 1 == 13


def test_training_is_repeatable() -> None:
    a = study.train("expected sarsa", agents=6, episodes=30, seed=4)[0]
    b = study.train("expected sarsa", agents=6, episodes=30, seed=4)[0]
    assert np.array_equal(a, b)


def test_expected_sarsa_finds_the_best_exploring_route() -> None:
    q, falls, _ = study.train("expected sarsa", agents=20, seed=9)
    assert all(len(study.route(p)) - 1 == 15 for p in q.argmax(axis=2))
    assert falls.sum(axis=1).mean() < 60


def test_stored_agents() -> None:
    agents = DATA["agents"]
    assert agents["q-learning"]["routes"] == {"edge": 500}
    assert agents["expected sarsa"]["routes"] == {"one row up": 500}
    assert agents["sarsa"]["routes"]["no route"] > 50
    assert agents["sarsa"]["falls per agent, all training"] < agents["q-learning"]["falls per agent, all training"] / 3
