"""A second module that requests the session-scoped fixture."""

from __future__ import annotations


def test_session_settings_other_module(session_settings: dict[str, float]) -> None:
    assert session_settings["drop"] == 1.0
