"""Hand check for PY10: sum-of-squares checksum and a tiny CPU task."""

from __future__ import annotations

import json
from pathlib import Path

from concurrency_lab import run_once

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    wait_checksum = sum(index * index for index in range(16))
    small_wait = run_once("serial", "wait", tasks=4, wait_delay=0.0)["checksum"]
    small_cpu = run_once("serial", "cpu", tasks=2, cpu_inner=5)["checksum"]
    payload = {
        "wait": {"tasks": 16, "formula": "sum of index * index for index 0 to 15", "checksum": wait_checksum},
        "small_wait": {"tasks": 4, "delay": 0.0, "checksum": small_wait},
        "small_cpu": {"tasks": 2, "inner": 5, "checksum": small_cpu},
        "tasks": 16,
        "workers": 8,
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
