"""Four runners for two workloads: wait-bound sleep and pure-Python CPU work."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import time
import timeit
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

MODES = ("serial", "threads", "processes", "asyncio")
WORKLOADS = ("wait", "cpu")
WORKERS = 8
TASKS = 16
WAIT_DELAY = 0.02
CPU_INNER = 1_000_000
REPEAT = 5

RESULTS = Path(__file__).resolve().parent / "results"


def wait_task(index: int, delay: float = WAIT_DELAY) -> int:
    time.sleep(delay)
    return index * index


def cpu_task(index: int, inner: int = CPU_INNER) -> int:
    total = 0
    for j in range(inner):
        total += (j * (index + 1)) % 97
    return total


def thread_wait(index: int, delay: float = WAIT_DELAY) -> tuple[int, int]:
    return wait_task(index, delay), threading.get_ident()


def thread_cpu(index: int, inner: int = CPU_INNER) -> tuple[int, int]:
    return cpu_task(index, inner), threading.get_ident()


def process_wait(index: int, delay: float = WAIT_DELAY) -> tuple[int, int]:
    return wait_task(index, delay), os.getpid()


def process_cpu(index: int, inner: int = CPU_INNER) -> tuple[int, int]:
    return cpu_task(index, inner), os.getpid()


async def wait_async(index: int, delay: float = WAIT_DELAY) -> int:
    await asyncio.sleep(delay)
    return index * index


async def cpu_async(index: int, inner: int = CPU_INNER) -> int:
    return cpu_task(index, inner)


async def _gather_wait(tasks: int, delay: float) -> list[int]:
    return list(await asyncio.gather(*(wait_async(i, delay) for i in range(tasks))))


async def _gather_cpu(tasks: int, inner: int) -> list[int]:
    return list(await asyncio.gather(*(cpu_async(i, inner) for i in range(tasks))))


def run_once(
    mode: str,
    workload: str,
    *,
    tasks: int = TASKS,
    workers: int = WORKERS,
    wait_delay: float = WAIT_DELAY,
    cpu_inner: int = CPU_INNER,
) -> dict[str, object]:
    """Run one workload in one mode and return checksum and worker count."""
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload: {workload}")
    indices = range(tasks)

    if workload == "wait":
        if mode == "serial":
            return {"checksum": sum(wait_task(i, wait_delay) for i in indices), "distinct_workers": 1}
        if mode == "asyncio":
            values = asyncio.run(_gather_wait(tasks, wait_delay))
            return {"checksum": sum(values), "distinct_workers": 1}
        if mode == "threads":
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pairs = list(pool.map(partial(thread_wait, delay=wait_delay), indices))
            return {"checksum": sum(value for value, _ in pairs), "distinct_workers": len({worker for _, worker in pairs})}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(partial(process_wait, delay=wait_delay), indices))
        return {"checksum": sum(value for value, _ in pairs), "distinct_workers": len({worker for _, worker in pairs})}

    if mode == "serial":
        return {"checksum": sum(cpu_task(i, cpu_inner) for i in indices), "distinct_workers": 1}
    if mode == "asyncio":
        values = asyncio.run(_gather_cpu(tasks, cpu_inner))
        return {"checksum": sum(values), "distinct_workers": 1}
    if mode == "threads":
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(partial(thread_cpu, inner=cpu_inner), indices))
        return {"checksum": sum(value for value, _ in pairs), "distinct_workers": len({worker for _, worker in pairs})}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pairs = list(pool.map(partial(process_cpu, inner=cpu_inner), indices))
    return {"checksum": sum(value for value, _ in pairs), "distinct_workers": len({worker for _, worker in pairs})}


def benchmark(repeat: int = REPEAT, tasks: int = TASKS, workers: int = WORKERS, wait_delay: float = WAIT_DELAY, cpu_inner: int = CPU_INNER) -> dict[str, object]:
    """Time each mode and workload with timeit.repeat, number=1, fastest of repeat runs."""
    results: dict[str, dict[str, object]] = {}
    reference: dict[str, int] = {}
    for workload in WORKLOADS:
        for mode in MODES:
            captured: list[dict[str, object]] = []

            def run(mode: str = mode, workload: str = workload, captured: list[dict[str, object]] = captured) -> dict[str, object]:
                out = run_once(mode, workload, tasks=tasks, workers=workers, wait_delay=wait_delay, cpu_inner=cpu_inner)
                captured.append(out)
                return out

            times = timeit.repeat(run, repeat=repeat, number=1)
            best = min(range(len(times)), key=times.__getitem__)
            out = captured[best]
            key = f"{workload}_{mode}"
            results[key] = {
                "seconds": round(times[best], 6),
                "times": [round(value, 6) for value in times],
                "checksum": out["checksum"],
                "distinct_workers": out["distinct_workers"],
            }
            if mode == "serial":
                reference[workload] = int(out["checksum"])

    mismatches = sum(
        1 for workload in WORKLOADS for mode in MODES if results[f"{workload}_{mode}"]["checksum"] != reference[workload]
    )
    return {
        "settings": {
            "repeat": repeat,
            "number": 1,
            "tasks": tasks,
            "workers": workers,
            "wait_delay": wait_delay,
            "cpu_inner": cpu_inner,
            "cpu_count": os.cpu_count(),
            "gil_enabled": None if not hasattr(sys, "_is_gil_enabled") else bool(sys._is_gil_enabled()),
            "timer": "timeit default timer, seconds, fastest of repeat runs",
        },
        "modes": list(MODES),
        "workloads": list(WORKLOADS),
        "checksum": {"serial": reference, "mismatches": mismatches},
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="small run that checks correctness and worker counts, not timing")
    parser.add_argument("--out", default="results/bench.json")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.smoke:
        payload = benchmark(repeat=1, tasks=4, workers=2, wait_delay=0.001, cpu_inner=1000)
        payload["smoke"] = True
        target = Path(args.out)
    else:
        payload = benchmark()
        payload["smoke"] = False
        target = Path(args.out)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"smoke": payload["smoke"], "settings": payload["settings"], "checksum": payload["checksum"]}, indent=2))
    for key, row in payload["results"].items():
        print(f"{key:18s} {row['seconds']:9.4f}s workers={row['distinct_workers']} checksum={row['checksum']}")


if __name__ == "__main__":
    main()
