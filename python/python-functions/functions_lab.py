"""Functions, closures and decorators used by the PY07 measurements."""

from __future__ import annotations

from functools import cache, wraps


def make_adder(n):
    """Return a closure that adds n to its argument."""
    def add(x):
        return x + n
    return add


def make_multipliers_bad(n):
    """Five closures that all read the loop variable i after the loop ends."""
    return [lambda x: x * i for i in range(n)]  # noqa: B023 - deliberate late-binding trap


def make_multipliers_good(n):
    """The default argument captures each value of i at definition time."""
    return [lambda x, i=i: x * i for i in range(n)]


def append_bad(item, bucket=[]):  # noqa: B006 - deliberate mutable-default trap
    bucket.append(item)
    return bucket


def append_good(item, bucket=None):
    if bucket is None:
        bucket = []
    bucket.append(item)
    return bucket


def make_counter():
    count = 0

    def increment(step=1):
        nonlocal count
        count += step
        return count

    return increment


def double(fn):
    def wrapper(*args, **kwargs):
        return 2 * fn(*args, **kwargs)

    return wrapper


def add_one(fn):
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs) + 1

    return wrapper


@double
@add_one
def double_outside(x):
    return x


@add_one
@double
def add_outside(x):
    return x


log = []


def mark(name):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            log.append(f"enter {name}")
            out = fn(*args, **kwargs)
            log.append(f"exit {name}")
            return out

        return wrapper

    return decorator


@mark("outer")
@mark("inner")
def ping():
    log.append("body")
    return "pong"


def add(a, b):
    """Add two numbers."""
    return a + b


def plain_decorator(fn):
    def wrapper(*args, **kwargs):
        """Wrapper doc."""
        return fn(*args, **kwargs)

    return wrapper


def good_decorator(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        """Wrapper doc."""
        return fn(*args, **kwargs)

    return wrapper


plain = plain_decorator(add)
good = good_decorator(add)


def repeat(times):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            return [fn(*args, **kwargs) for _ in range(times)]

        return wrapper

    return decorator


square_base_calls = 0


@repeat(3)
def square(x):
    global square_base_calls
    square_base_calls += 1
    return x * x


def count_calls(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        wrapper.calls += 1
        return fn(*args, **kwargs)

    wrapper.calls = 0
    return wrapper


counted_add = count_calls(add)

naive_calls = 0


def fib_naive(n):
    global naive_calls
    naive_calls += 1
    return n if n < 2 else fib_naive(n - 1) + fib_naive(n - 2)


cached_calls = 0


@cache
def fib_cached(n):
    global cached_calls
    cached_calls += 1
    return n if n < 2 else fib_cached(n - 1) + fib_cached(n - 2)
