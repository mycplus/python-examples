# Euclidean algorithm in Python

[![euclidean-algorithm](https://github.com/mycplus/python-examples/actions/workflows/euclidean-algorithm.yml/badge.svg)](https://github.com/mycplus/python-examples/actions/workflows/euclidean-algorithm.yml)

Companion code for [Euclidean Algorithm: GCD Program in C, C++, Java, Python, C#, PHP and JavaScript](https://www.mycplus.com/computer-science/algorithms/euclidean-algorithm/) on MYCPLUS: the greatest common divisor, the least common multiple, the extended Euclidean algorithm and the modular inverse. The same program exists in seven languages and every version prints the same output.

| File | What it is |
| --- | --- |
| `euclid.py` | `gcd()`, `lcm()`, `gcd_all()`, `extended_gcd()`, `mod_inverse()` and the demo |
| `rsa_example.py` | A textbook RSA key with tiny primes, for learning only |
| `tests/test_euclid.py` | `unittest` tests |

Requires Python 3.10 or later; no third-party packages at run time.

## Build and test

```sh
python3 euclid.py
python3 rsa_example.py
python3 -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.10 to 3.14, on Linux and Windows; `ruff` 0.16.9 and `mypy --strict` 2.3.1 report nothing.
- `gcd()` and `lcm()` agree with `math.gcd()` and `math.lcm()` for all pairs from -300 to 300.
- `mod_inverse()` agrees with `pow(a, -1, m)` for every modulus from 2 to 200.
- Numbers with more than 100 digits work.
- The demo prints exactly `tests/expected/euclid.txt`, the same file in all seven repositories.
