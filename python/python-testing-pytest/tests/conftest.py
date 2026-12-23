"""Shared fixtures and a small hook that records how often scoped fixtures run."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"
TRACKED = ["fresh_scores", "module_rows", "session_settings", "tmp_path"]
USAGE: Counter[str] = Counter()
SETUPS: Counter[str] = Counter()


@pytest.fixture
def fresh_scores() -> list[float]:
    SETUPS["fresh_scores"] += 1
    return [72.0, 84.0, 96.0]


@pytest.fixture(scope="module")
def module_rows() -> list[float]:
    SETUPS["module_rows"] += 1
    return [60.0, 70.0, 80.0]


@pytest.fixture(scope="session")
def session_settings() -> dict[str, float]:
    SETUPS["session_settings"] += 1
    return {"pass_mark": 60.0, "drop": 1.0}


def pytest_collection_modifyitems(session, config, items) -> None:
    for item in items:
        names = set(item.fixturenames)
        for name in TRACKED:
            if name in names:
                USAGE[name] += 1


def pytest_sessionfinish(session, exitstatus) -> None:
    RESULTS.mkdir(exist_ok=True)
    payload = {
        "exitstatus": int(exitstatus),
        "tests_collected": int(session.testscollected),
        "setups": {name: SETUPS.get(name, 0) for name in TRACKED},
        "usage": {name: USAGE.get(name, 0) for name in TRACKED},
    }
    (RESULTS / "fixture-counts.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
