"""A deterministic event log and the container helpers used in PY05."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

REGIONS = ["north", "south", "east", "west", "central", "island"]
EVENTS = ["view", "search", "cart", "purchase", "refund", "support", "login", "logout"]
N = 200_000
SEED = 0
QUERY_SEED = 1
QUERY_COUNT = 1_000


def build_log(n: int = N, seed: int = SEED) -> dict[str, list]:
    """Return ids, regions and events drawn from one seeded generator."""
    rng = random.Random(seed)
    ids = [rng.randrange(50_000) for _ in range(n)]
    regions = [rng.choice(REGIONS) for _ in range(n)]
    events = [rng.choice(EVENTS) for _ in range(n)]
    return {"ids": ids, "regions": regions, "events": events}


def make_queries(count: int = QUERY_COUNT, seed: int = QUERY_SEED) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(60_000) for _ in range(count)]


def membership_hits(container, queries: list[int]) -> int:
    return sum(query in container for query in queries)


def unique_in_order(values: list) -> list:
    return list(dict.fromkeys(values))


def count_manual(values: list) -> dict:
    counts: dict = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def group_events(regions: list[str], events: list[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for region, event in zip(regions, events):
        grouped[region].append(event)
    return grouped


def pair_counts(regions: list[str], events: list[str]) -> Counter:
    return Counter(zip(regions, events))


def string_pair_counts(regions: list[str], events: list[str]) -> Counter:
    return Counter(f"{region}|{event}" for region, event in zip(regions, events))
