"""Combine the Windows and Ubuntu timing captures into the ranges cited in the article."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    win = json.loads((RESULTS / "functions-windows.json").read_text(encoding="utf-8"))
    ubu = json.loads((RESULTS / "functions-ubuntu.json").read_text(encoding="utf-8"))
    fib = [win["fib"]["timing"]["ratio"], ubu["fib"]["timing"]["ratio"]]
    overhead = [win["overhead"]["ratio"], ubu["overhead"]["ratio"]]
    payload = {
        "machines": {"windows": "Windows 11, Python 3.14.6", "ubuntu": "Ubuntu 24.04.5, Python 3.12.3"},
        "fib_ratio": {"min": min(fib), "max": max(fib), "windows": fib[0], "ubuntu": fib[1]},
        "overhead_ratio": {"min": min(overhead), "max": max(overhead), "windows": overhead[0], "ubuntu": overhead[1]},
        "method": "timeit.repeat, fastest of five batches; naive fib(30) one call per batch; cold cached fib(30) 200 calls per batch then divided; plain and counted add 200,000 calls per batch",
        "note": "Ratios are machine-specific and reported as a range across the two captures. Call counts are portable.",
    }
    (RESULTS / "timing-range.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
