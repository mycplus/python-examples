"""Threads, processes and asyncio on real requests, real computing and tiny tasks, with equal limits.

A small web server in its own process answers every request after 50 milliseconds.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

DELAY = 0.05
REQUESTS = 200
AT_ONCE = (1, 8, 32, 128)
REPEAT = 5


async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    await reader.readuntil(b"\r\n\r\n")
    await asyncio.sleep(DELAY)
    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello")
    await writer.drain()
    writer.close()


def serve(port) -> None:
    async def run() -> None:
        server = await asyncio.start_server(answer, "127.0.0.1", 0, backlog=1024)
        port.put(server.sockets[0].getsockname()[1])
        await server.serve_forever()

    asyncio.run(run())


def fetch(port: int) -> int:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=30) as response:
        return len(response.read())


async def fetch_async(port: int, limit: asyncio.Semaphore) -> int:
    async with limit:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        data = await reader.read()
        writer.close()
        return len(data.rsplit(b"\r\n\r\n", 1)[1])


async def fetch_all(port: int, count: int, at_once: int) -> int:
    limit = asyncio.Semaphore(at_once)
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(fetch_async(port, limit)) for _ in range(count)]
    return sum(task.result() for task in tasks)


def count_primes(limit: int) -> int:
    return sum(all(n % d for d in range(2, int(n**0.5) + 1)) for n in range(2, limit))


def checksum(block: bytes) -> str:
    return hashlib.sha256(block).hexdigest()


def square(n: int) -> int:
    return n * n


def fastest(job, repeat: int = REPEAT) -> float:
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        job()
        times.append(time.perf_counter() - start)
    return round(min(times), 4)


def requests_study() -> dict[str, dict[str, float]]:
    context = multiprocessing.get_context("spawn")
    port_box = context.Queue()
    server = context.Process(target=serve, args=(port_box,), daemon=True)
    server.start()
    port = port_box.get(timeout=30)
    out: dict[str, dict[str, float]] = {"threads": {}, "asyncio": {}}
    try:
        for n in AT_ONCE:
            count = REQUESTS if n > 1 else 20
            with ThreadPoolExecutor(n) as pool:
                assert sum(pool.map(fetch, [port] * count)) == 5 * count
                seconds = fastest(lambda pool=pool, count=count: list(pool.map(fetch, [port] * count)), 3)
            out["threads"][str(n)] = round(seconds * REQUESTS / count, 4)
            assert asyncio.run(fetch_all(port, count, n)) == 5 * count
            seconds = fastest(lambda count=count, n=n: asyncio.run(fetch_all(port, count, n)), 3)
            out["asyncio"][str(n)] = round(seconds * REQUESTS / count, 4)
    finally:
        server.terminate()
        server.join()
    return out


def computing_study(workers: int) -> dict[str, dict[str, float]]:
    limits, blocks = [120_000] * 8, [os.urandom(1 << 20) * 64] * 8
    out: dict[str, dict[str, float]] = {}
    with ThreadPoolExecutor(workers) as threads, ProcessPoolExecutor(workers) as processes:
        list(processes.map(square, range(100)))
        out["primes in Python"] = {
            "one by one": fastest(lambda: [count_primes(n) for n in limits]),
            "threads": fastest(lambda: list(threads.map(count_primes, limits))),
            "processes": fastest(lambda: list(processes.map(count_primes, limits))),
        }
        out["SHA-256 in C, 512 MB"] = {
            "one by one": fastest(lambda: [checksum(b) for b in blocks], 3),
            "threads": fastest(lambda: list(threads.map(checksum, blocks)), 3),
            "processes": fastest(lambda: list(processes.map(checksum, blocks)), 3),
        }
        numbers = range(20_000)
        out["20,000 tiny tasks"] = {
            "one by one": fastest(lambda: [square(n) for n in numbers]),
            "processes": fastest(lambda: list(processes.map(square, numbers)), 2),
            "processes, chunksize=1000": fastest(lambda: list(processes.map(square, numbers, chunksize=1000))),
        }
    return out


def pool_start(workers: int) -> dict[str, float]:
    """Milliseconds until a new pool has answered once, for each way of starting processes."""
    out = {}
    for method in multiprocessing.get_all_start_methods():

        def start(method: str = method) -> None:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context(method)) as pool:
                list(pool.map(square, range(workers)))

        out[method] = round(1000 * fastest(start), 1)
    return {"default": multiprocessing.get_start_method(), **out}


async def blocked_loop() -> dict[str, float]:
    """Ten jobs of 0.1 seconds in asyncio: awaited, blocking, and moved to threads."""

    async def awaited() -> None:
        await asyncio.sleep(0.1)

    async def blocking() -> None:
        time.sleep(0.1)  # noqa: ASYNC251 - the mistake itself

    async def in_threads() -> None:
        await asyncio.to_thread(time.sleep, 0.1)

    out = {}
    for name, job in (("await asyncio.sleep", awaited), ("time.sleep", blocking), ("asyncio.to_thread", in_threads)):
        start = time.perf_counter()
        await asyncio.gather(*(job() for _ in range(10)))
        out[name] = round(time.perf_counter() - start, 2)
    return out


def lost_updates(threads: int = 4, each: int = 200_000) -> dict[str, int]:
    """Several threads add to one number, without and with a lock."""
    lock = threading.Lock()
    box = {"plain": 0, "locked": 0}

    def plain() -> None:
        for _ in range(each):
            box["plain"] += 1

    def locked() -> None:
        for _ in range(each):
            with lock:
                box["locked"] += 1

    for job in (plain, locked):
        workers = [threading.Thread(target=job) for _ in range(threads)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
    return {"expected": threads * each, "without a lock": box["plain"], "with a lock": box["locked"]}


def tickets(seats: int = 100, threads: int = 8) -> dict[str, int]:
    """Look first, sell second: the gap between the two lets several threads sell the same seat."""

    def sell(lock) -> int:
        box = {"free": seats, "sold": 0}

        def counter() -> None:
            while True:
                with lock:
                    if box["free"] <= 0:
                        return
                    time.sleep(0.0001)  # stands for asking a database
                    box["free"] -= 1
                    box["sold"] += 1

        workers = [threading.Thread(target=counter) for _ in range(threads)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        return box["sold"]

    return {"seats": seats, "sold without a lock": sell(contextlib.nullcontext()), "sold with a lock": sell(threading.Lock())}


def missing_guard() -> str:
    """A process pool at the top level of a script, without `if __name__ == "__main__"`."""
    code = "from concurrent.futures import ProcessPoolExecutor\n\ndef square(n):\n    return n * n\n\nwith ProcessPoolExecutor(2) as pool:\n    print(list(pool.map(square, range(3))))\n"
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / "script.py"
        script.write_text(code, encoding="utf-8")
        run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120, check=False)
    if run.returncode == 0:
        return "works: " + run.stdout.strip()
    return "fails: " + ("RuntimeError: " if "RuntimeError" in run.stderr else "") + ("An attempt has been made to start a new process" if "An attempt has been made to start a new process" in run.stderr else "other error")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/real-work.json")
    args = parser.parse_args()
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    data = {
        "python": sys.version.split()[0],
        "global lock": sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True,
        "cores": cores,
        f"{REQUESTS} requests, seconds by number at once": requests_study(),
        f"computing with {cores} workers, seconds": computing_study(cores),
        "start of a pool, milliseconds": pool_start(cores),
        "ten jobs in asyncio, seconds": asyncio.run(blocked_loop()),
        "four threads add to one number": lost_updates(),
        "eight threads sell tickets": tickets(),
        "process pool without a main guard": missing_guard(),
    }
    Path(args.out).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for name, value in data.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
