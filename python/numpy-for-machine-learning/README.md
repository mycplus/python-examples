# NumPy for Machine Learning

Companion code for [NumPy for Machine Learning: Arrays, Broadcasting and Vectorization](https://www.mycplus.com/programming/python/numpy-for-machine-learning/) on MYCPLUS. One distance matrix written three ways, timed on one machine, plus a broadcasting mistake that runs without error and changes 18 of 30 nearest-neighbour answers.

| File | What it is |
| --- | --- |
| `distance_matrix.py` | The same pairwise distances in Python loops, a broadcast expression and a matrix product; warm-up, five timed runs, median and range written to JSON |
| `broadcasting_bug.py` | Correct column centring against a row-centring mistake that keeps the shape and changes neighbour answers |
| `tests/` | Eleven tests for agreement between implementations, the cancellation clip, generator reproducibility, the timing helper and the bug's effects |
| `results/` | Captures and JSON from Windows 11 and Ubuntu 24.04.5, plus `distance_timing-threads-default.txt` and `distance_timing-threads-1.txt`: the same benchmark on a 2-vCPU Ubuntu 22.04 machine with BLAS threads at the default and pinned to one (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`) |

## Method

`a` is 600 by 16, `b` is 400 by 16, float64. All three implementations run on the same arrays. Each is warmed up once, then timed five times; the median is reported with the minimum and maximum. The BLAS thread count is left at its default, so the matrix-product number includes the library's own parallelism.

## Run

```sh
python -m pip install -r requirements.txt
python distance_matrix.py
python broadcasting_bug.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with the pinned versions.
- `ruff check` is clean.
- The eleven tests pass.
- The three implementations agree within 1e-10 on small arrays, and the broadcasting demo prints exactly the committed output.
