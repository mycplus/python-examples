"""Tests for the four runners: identical checksums and worker counts."""

from __future__ import annotations

import concurrency_lab as lab


def test_wait_modes_match_serial_and_use_two_workers() -> None:
    tasks, workers = 6, 2
    serial = lab.run_once("serial", "wait", tasks=tasks, workers=workers, wait_delay=0.05)
    threads = lab.run_once("threads", "wait", tasks=tasks, workers=workers, wait_delay=0.05)
    processes = lab.run_once("processes", "wait", tasks=tasks, workers=workers, wait_delay=0.05)
    asyncio_run = lab.run_once("asyncio", "wait", tasks=tasks, workers=workers, wait_delay=0.05)
    expected = sum(index * index for index in range(tasks))
    for result in (serial, threads, processes, asyncio_run):
        assert result["checksum"] == expected
    assert serial["distinct_workers"] == 1
    assert asyncio_run["distinct_workers"] == 1
    assert threads["distinct_workers"] == workers
    assert processes["distinct_workers"] == workers


def test_cpu_modes_match_serial_and_use_two_workers() -> None:
    tasks, workers = 8, 2
    serial = lab.run_once("serial", "cpu", tasks=tasks, workers=workers, cpu_inner=300000)
    threads = lab.run_once("threads", "cpu", tasks=tasks, workers=workers, cpu_inner=300000)
    processes = lab.run_once("processes", "cpu", tasks=tasks, workers=workers, cpu_inner=300000)
    asyncio_run = lab.run_once("asyncio", "cpu", tasks=tasks, workers=workers, cpu_inner=300000)
    for result in (threads, processes, asyncio_run):
        assert result["checksum"] == serial["checksum"]
    assert serial["distinct_workers"] == 1
    assert threads["distinct_workers"] == workers
    assert processes["distinct_workers"] == workers
    assert asyncio_run["distinct_workers"] == 1


def test_serial_uses_one_worker() -> None:
    assert lab.run_once("serial", "wait", tasks=3, wait_delay=0.001)["distinct_workers"] == 1
    assert lab.run_once("serial", "cpu", tasks=3, cpu_inner=100)["distinct_workers"] == 1


def test_asyncio_uses_one_worker() -> None:
    assert lab.run_once("asyncio", "wait", tasks=5, wait_delay=0.001)["distinct_workers"] == 1
    assert lab.run_once("asyncio", "cpu", tasks=3, cpu_inner=100)["distinct_workers"] == 1


def test_unknown_mode_rejected() -> None:
    try:
        lab.run_once("greenlets", "wait", tasks=2, wait_delay=0.001)
    except ValueError as error:
        assert "unknown mode" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_unknown_workload_rejected() -> None:
    try:
        lab.run_once("serial", "network", tasks=2)
    except ValueError as error:
        assert "unknown workload" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_benchmark_records_all_modes_and_matching_checksums() -> None:
    payload = lab.benchmark(repeat=1, tasks=2, workers=1, wait_delay=0.001, cpu_inner=1000)
    assert payload["checksum"]["mismatches"] == 0
    assert set(payload["results"]) == {f"{workload}_{mode}" for workload in lab.WORKLOADS for mode in lab.MODES}
    assert payload["settings"]["tasks"] == 2
    assert payload["settings"]["workers"] == 1
    assert payload["settings"]["repeat"] == 1
    assert payload["results"]["wait_serial"]["checksum"] == 1
    for row in payload["results"].values():
        assert row["seconds"] >= 0.0
        assert len(row["times"]) == 1


def test_hand_values_for_small_tasks() -> None:
    assert lab.run_once("serial", "wait", tasks=4, wait_delay=0.0)["checksum"] == 14
    assert sum(index * index for index in range(16)) == 1240
    assert lab.run_once("serial", "cpu", tasks=2, cpu_inner=5)["checksum"] == 30
