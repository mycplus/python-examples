"""The same two jobs three ways: waiting for a server, and computing. Runs without any libraries."""

import asyncio
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def ask_server(number):
    time.sleep(0.05)  # stands for a slow answer from a server
    return number


async def ask_server_async(number):
    await asyncio.sleep(0.05)
    return number


async def ask_all(count, at_once=20):
    limit = asyncio.Semaphore(at_once)

    async def one(number):
        async with limit:
            return await ask_server_async(number)

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(one(number)) for number in range(count)]
    return [task.result() for task in tasks]


def count_primes(limit):
    return sum(all(n % d for d in range(2, int(n**0.5) + 1)) for n in range(2, limit))


def timed(label, job):
    start = time.perf_counter()
    job()
    print(f"{label:28} {time.perf_counter() - start:5.2f} s")


if __name__ == "__main__":
    cores = os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()
    limits = [120_000] * 8
    with ThreadPoolExecutor(20) as threads, ProcessPoolExecutor(cores) as processes:
        timed("40 answers, one by one", lambda: [ask_server(n) for n in range(40)])
        timed("40 answers, 20 threads", lambda: list(threads.map(ask_server, range(40))))
        timed("40 answers, asyncio", lambda: asyncio.run(ask_all(40)))
        timed("primes, one by one", lambda: [count_primes(n) for n in limits])
        timed("primes, 20 threads", lambda: list(threads.map(count_primes, limits)))
        timed(f"primes, {cores} processes", lambda: list(processes.map(count_primes, limits)))
