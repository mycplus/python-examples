"""Four decorators worth copying: a timer, a retry, a registry and a cache."""

import functools
import inspect
import time


def timed(fn):
    """Print how long each call takes. Works for normal and for async functions."""
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return await fn(*args, **kwargs)
            finally:
                print(f"{fn.__name__} took {time.perf_counter() - start:.2f} s")

    else:

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                print(f"{fn.__name__} took {time.perf_counter() - start:.2f} s")

    return wrapper


def retry(times, on=Exception, wait=0.0):
    """Call the function again when it raises `on`, at most `times` times in total."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except on as error:
                    if attempt == times:
                        raise
                    print(f"{fn.__name__}: attempt {attempt} failed ({error})")
                    time.sleep(wait * 2 ** (attempt - 1))

        return wrapper

    return decorator


COMMANDS = {}


def command(name):
    """Remember the function under a name and give it back unchanged."""

    def decorator(fn):
        COMMANDS[name] = fn
        return fn

    return decorator


answers = iter([ConnectionError("no answer"), ConnectionError("no answer"), 42])


@command("fetch")
@timed
@retry(times=3, on=ConnectionError, wait=0.05)
def fetch():
    answer = next(answers)
    if isinstance(answer, Exception):
        raise answer
    return answer


@functools.lru_cache(maxsize=256)
def word_count(path):
    print("reading", path)
    with open(path, encoding="utf-8") as file:
        return len(file.read().split())


if __name__ == "__main__":
    print("result:", COMMANDS["fetch"]())
    print(word_count(__file__) == word_count(__file__), word_count.cache_info())
