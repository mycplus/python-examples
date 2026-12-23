# Windows results, Python concurrency by workload

## Environment
```text
Windows-11-10.0.26300-SP0
3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)]
cpus 12
pytest 9.0.2
```
exit code: 0

## Unit tests
```text
........                                                                 [100%]
8 passed in 2.14s
```
exit code: 0

## ruff check
```text
All checks passed!
```
exit code: 0

## hand_check.py
```text
{
  "wait": {
    "tasks": 16,
    "formula": "sum of index * index for index 0 to 15",
    "checksum": 1240
  },
  "small_wait": {
    "tasks": 4,
    "delay": 0.0,
    "checksum": 14
  },
  "small_cpu": {
    "tasks": 2,
    "inner": 5,
    "checksum": 30
  },
  "tasks": 16,
  "workers": 8
}
```
exit code: 0

## smoke benchmark
```text
{
  "smoke": true,
  "settings": {
    "repeat": 1,
    "number": 1,
    "tasks": 4,
    "workers": 2,
    "wait_delay": 0.001,
    "cpu_inner": 1000,
    "cpu_count": 12,
    "gil_enabled": true,
    "timer": "timeit default timer, seconds, fastest of repeat runs"
  },
  "checksum": {
    "serial": {
      "wait": 14,
      "cpu": 190105
    },
    "mismatches": 0
  }
}
wait_serial           0.0065s workers=1 checksum=14
wait_threads          0.0046s workers=2 checksum=14
wait_processes        0.2262s workers=1 checksum=14
wait_asyncio          0.0161s workers=1 checksum=14
cpu_serial            0.0003s workers=1 checksum=190105
cpu_threads           0.0010s workers=1 checksum=190105
cpu_processes         0.2101s workers=1 checksum=190105
cpu_asyncio           0.0016s workers=1 checksum=190105
```
exit code: 0

## summarize_results.py
```text
{
  "checksum": {
    "wait": 1240,
    "cpu": 767996930,
    "mismatches": 0
  },
  "worker_counts": {
    "wait": {
      "windows": {
        "serial": 1,
        "threads": 8,
        "processes": 8,
        "asyncio": 1
      },
      "ubuntu": {
        "serial": 1,
        "threads": 8,
        "processes": 8,
        "asyncio": 1
      }
    },
    "cpu": {
      "windows": {
        "serial": 1,
        "threads": 8,
        "processes": 8,
        "asyncio": 1
      },
      "ubuntu": {
        "serial": 1,
        "threads": 8,
        "processes": 8,
        "asyncio": 1
      }
    }
  },
  "speedup": {
    "wait": {
      "serial": {
        "windows": 1.0,
        "ubuntu": 1.0,
        "min": 1.0,
        "max": 1.0
      },
      "threads": {
        "windows": 7.61,
        "ubuntu": 7.63,
        "min": 7.61,
        "max": 7.63
      },
      "processes": {
        "windows": 0.91,
        "ubuntu": 6.09,
        "min": 0.91,
        "max": 6.09
      },
      "asyncio": {
        "windows": 14.01,
        "ubuntu": 15.63,
        "min": 14.01,
        "max": 15.63
      }
    },
    "cpu": {
      "serial": {
        "windows": 1.0,
        "ubuntu": 1.0,
        "min": 1.0,
        "max": 1.0
      },
      "threads": {
        "windows": 0.98,
        "ubuntu": 0.98,
        "min": 0.98,
        "max": 0.98
      },
      "processes": {
        "windows": 2.05,
        "ubuntu": 4.22,
        "min": 2.05,
        "max": 4.22
      },
      "asyncio": {
        "windows": 0.98,
        "ubuntu": 0.99,
        "min": 0.98,
        "max": 0.99
      }
    }
  }
}
```
exit code: 0

