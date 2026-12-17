"""The tiny hand-checked log: membership, dedupe, counting and tuple keys."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import containers

RESULTS = Path(__file__).resolve().parent / "results"

TINY_IDS = [1, 2, 1, 3, 2, 1]
TINY_REGIONS = ["north", "north", "south", "north", "south", "south"]
TINY_EVENTS = ["view", "buy", "view", "buy", "buy", "view"]
QUERIES = [1, 4, 2, 7]


def main() -> None:
    ordered = containers.unique_in_order(TINY_IDS)
    as_set = set(TINY_IDS)
    expected_hits = [query in TINY_IDS for query in QUERIES]
    list_hits = [query in TINY_IDS for query in QUERIES]
    set_hits = [query in as_set for query in QUERIES]
    dict_hits = [query in dict.fromkeys(TINY_IDS) for query in QUERIES]
    counts = Counter(TINY_EVENTS)
    manual = containers.count_manual(TINY_EVENTS)
    pairs = containers.pair_counts(TINY_REGIONS, TINY_EVENTS)

    print("ordered unique", ordered, "set", sorted(as_set))
    print("queries", QUERIES, "expected", expected_hits)
    print("list", list_hits, "set", set_hits, "dict", dict_hits)
    print("event counts", dict(sorted(counts.items())))
    print("manual counts match", manual == dict(counts))
    print("pair counts", sorted((f"{region}|{event}", count) for (region, event), count in pairs.items()))
    print("pair total", sum(pairs.values()))

    payload = {
        "ids": TINY_IDS,
        "ordered_unique": ordered,
        "set_unique": sorted(as_set),
        "queries": QUERIES,
        "expected_hits": expected_hits,
        "list_hits": list_hits,
        "set_hits": set_hits,
        "dict_hits": dict_hits,
        "event_counts": dict(sorted(counts.items())),
        "manual_equal": manual == dict(counts),
        "pairs": {f"{region}|{event}": count for (region, event), count in sorted(pairs.items())},
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
