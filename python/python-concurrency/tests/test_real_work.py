"""Tests for the fair comparison: every request is answered, and a lock keeps the ticket count right."""

from __future__ import annotations

import asyncio

import quick_start
import real_work


def test_threads_and_asyncio_get_every_answer(monkeypatch) -> None:
    monkeypatch.setattr(real_work, "REQUESTS", 16)
    monkeypatch.setattr(real_work, "AT_ONCE", (8,))
    seconds = real_work.requests_study()
    for runner in ("threads", "asyncio"):
        assert 2 * real_work.DELAY * 0.9 <= seconds[runner]["8"] < 16 * real_work.DELAY
    assert asyncio.run(quick_start.ask_all(10, at_once=5)) == list(range(10))
    assert quick_start.count_primes(100) == 25


def test_a_lock_prevents_selling_a_seat_twice() -> None:
    result = real_work.tickets(seats=30, threads=4)
    assert result["sold with a lock"] == 30
    assert result["sold without a lock"] >= 30
