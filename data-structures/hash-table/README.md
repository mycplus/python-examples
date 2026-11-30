# Hash Table in Python

[![hash-table](https://github.com/mycplus/python-examples/actions/workflows/hash-table.yml/badge.svg)](https://github.com/mycplus/python-examples/actions/workflows/hash-table.yml)

Companion code for [Hash Table in C, C++, Java, Python and C#: Chaining, Open Addressing and Load Factor](https://www.mycplus.com/computer-science/data-structures/hash-table/) on MYCPLUS.

| File | What it is |
| --- | --- |
| `maps.py` | `ChainMap` (separate chaining) and `OpenMap` (linear probing with tombstones), both generic |
| `chain_demo.py` | Puts, overwrites, gets and removes string keys, then key0 to key99, and prints the article's `chaining` output |
| `open_demo.py` | Shows linear probing and a tombstone, then inserts 0 to 99, and prints the article's `open_addressing` output |
| `tests/test_maps.py` | `unittest` tests for both maps and the demo outputs |
| `tests/expected/` | The exact output of each demo |

Both maps start at 8 buckets or slots, double when the next new key would push the live entries above three quarters of the capacity, and rehash every live entry. `get()` returns `None` for a missing key. `None` values are not supported, because `None` is the missing marker.

Requires Python 3.10 or later. No third-party packages are needed to run the code; CI installs pinned versions of `ruff` (0.16.9) and `mypy` (2.3.1) for checking.

## Run and test

```sh
python3 chain_demo.py
python3 open_demo.py
python3 -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.10 to 3.14, on Linux and Windows.
- `ruff check` and `mypy --strict` report nothing.
- Both maps agree with `dict` over 100,000 random put, get and remove operations, including duplicate updates, missing keys and removals of absent keys, and the capacity stays at least `live / 0.75`.
- Both maps start at capacity 8 and double it when a new key would take the live count past 6, 12, 24, 48 and 96, which reaches capacity 256 for 100 entries.
- Both maps survive 100,000 churn cycles and five resizes; the size stays exact and every live key is still found.
- `OpenMap` finds a key behind a tombstone, and its churn cycles run at a fixed capacity, so tombstones are reused rather than leaked.
- `ChainMap` keeps colliding keys apart: 20 keys that share one bucket are all found and removed.
- `get` returns `None` for a missing key, and an empty map reports size 0 and capacity 8.
- The two demos print exactly the output shown in the article.

No timing or memory figure is printed, so every line this example outputs is checked.
