"""PY05 measurements: membership, dedupe, counting, memory and grouped keys."""

from __future__ import annotations

import gc
import json
import platform
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

import containers

RESULTS = Path(__file__).resolve().parent / "results"


def best_of(function, repeats: int = 3):
    best = None
    result = None
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - start
        best = elapsed if best is None else min(best, elapsed)
    return best, result


def average_of(function, repeats: int = 100) -> float:
    total = 0.0
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        total += time.perf_counter() - start
    return total / repeats


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    log = containers.build_log()
    ids, regions, events = log["ids"], log["regions"], log["events"]
    queries = containers.make_queries()
    unique = set(ids)
    mapping = dict.fromkeys(ids)
    hits = containers.membership_hits(ids, queries)

    print("python", sys.version.split()[0], "|", platform.system(), platform.release())
    print("rows", len(ids), "unique ids", len(unique), "queries", len(queries), "hits", hits)

    containers.membership_hits(ids[:2_000], queries[:200])

    list_time, _ = best_of(lambda: containers.membership_hits(ids, queries), repeats=3)
    set_time = average_of(lambda: containers.membership_hits(unique, queries), repeats=100)
    dict_time = average_of(lambda: containers.membership_hits(mapping, queries), repeats=100)
    membership = {
        "list_ms": round(list_time * 1000, 1),
        "set_ms": round(set_time * 1000, 3),
        "dict_ms": round(dict_time * 1000, 3),
        "ratio": round(list_time / set_time),
    }
    print(
        "membership ms list", membership["list_ms"],
        "set", f"{membership['set_ms']:.3f}",
        "dict", f"{membership['dict_ms']:.3f}",
        "list_over_set", membership["ratio"],
    )

    scaling = []
    for n in (10_000, 50_000, 100_000, 200_000):
        rows = ids[:n]
        row_set = set(rows)
        row_dict = dict.fromkeys(rows)
        list_n, _ = best_of(lambda rows=rows: containers.membership_hits(rows, queries), repeats=3)
        set_n = average_of(lambda row_set=row_set: containers.membership_hits(row_set, queries), repeats=100)
        dict_n = average_of(lambda row_dict=row_dict: containers.membership_hits(row_dict, queries), repeats=100)
        row = {
            "rows": n,
            "list_ms": round(list_n * 1000, 1),
            "set_ms": round(set_n * 1000, 3),
            "dict_ms": round(dict_n * 1000, 3),
        }
        scaling.append(row)
        print("scaling", row)

    set_build, _ = best_of(lambda: set(ids), repeats=5)
    ordered_build, ordered = best_of(lambda: containers.unique_in_order(ids), repeats=5)
    first_seen = []
    seen = set()
    for value in ids:
        if value not in seen:
            seen.add(value)
            first_seen.append(value)
    dedupe = {
        "set_ms": round(set_build * 1000, 2),
        "dict_ms": round(ordered_build * 1000, 2),
        "unique": len(ordered),
        "order_matches": ordered == first_seen,
        "first_five": ordered[:5],
    }
    print("dedupe", dedupe)

    counter_time, counts = best_of(lambda: Counter(events), repeats=5)
    manual_time, manual = best_of(lambda: containers.count_manual(events), repeats=5)
    counting = {
        "counter_ms": round(counter_time * 1000, 2),
        "manual_ms": round(manual_time * 1000, 2),
        "equal": counts == manual,
        "top": [[event, count] for event, count in counts.most_common(5)],
    }
    print("counting", counting)

    tuple_time, pairs = best_of(lambda: containers.pair_counts(regions, events), repeats=5)
    string_time, strings = best_of(lambda: containers.string_pair_counts(regions, events), repeats=5)
    pair_summary = {
        "tuple_ms": round(tuple_time * 1000, 2),
        "string_ms": round(string_time * 1000, 2),
        "equal": {f"{region}|{event}": count for (region, event), count in pairs.items()} == dict(strings),
        "total": sum(pairs.values()),
        "top": [[f"{region}|{event}", count] for (region, event), count in pairs.most_common(3)],
    }
    print("pairs", pair_summary)

    sizes = {
        "list_bytes": sys.getsizeof(ids),
        "tuple_bytes": sys.getsizeof(tuple(ids)),
        "set_bytes": sys.getsizeof(unique),
        "dict_bytes": sys.getsizeof(mapping),
    }
    gc.collect()
    tracemalloc.start()
    set_small = set(ids)
    _, set_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    gc.collect()
    tracemalloc.start()
    ordered_small = list(dict.fromkeys(ids))
    _, ordered_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    sizes["set_peak_mb"] = round(set_peak / 1_000_000, 3)
    sizes["dict_peak_mb"] = round(ordered_peak / 1_000_000, 3)
    print("sizes", sizes, "built", len(set_small), len(ordered_small))

    grouped = containers.group_events(regions, events)
    groups = {region: len(items) for region, items in grouped.items()}
    print("groups", dict(sorted(groups.items())))

    payload = {
        "python": sys.version.split()[0],
        "system": f"{platform.system()} {platform.release()}",
        "rows": len(ids),
        "unique_ids": len(unique),
        "queries": len(queries),
        "hits": hits,
        "membership": membership,
        "scaling": scaling,
        "dedupe": dedupe,
        "counting": counting,
        "pairs": pair_summary,
        "sizes": sizes,
        "groups": groups,
    }
    (RESULTS / "containers.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote containers.json")


if __name__ == "__main__":
    main()
