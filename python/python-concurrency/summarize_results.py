"""Derive speedup ranges, worker counts and checksums from the two benchmark captures."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODES = ("serial", "threads", "processes", "asyncio")
WORKLOADS = ("wait", "cpu")


def main() -> None:
    win = json.loads((RESULTS / "bench.json").read_text(encoding="utf-8"))
    ubu = json.loads((RESULTS / "bench-ubuntu.json").read_text(encoding="utf-8"))
    raw = {"windows": {}, "ubuntu": {}}
    worker_counts = {}
    for label, payload in (("windows", win), ("ubuntu", ubu)):
        for workload in WORKLOADS:
            raw[label][workload] = {mode: payload["results"][f"{workload}_{mode}"]["seconds"] for mode in MODES}
            worker_counts.setdefault(workload, {})[label] = {mode: payload["results"][f"{workload}_{mode}"]["distinct_workers"] for mode in MODES}
    speedup = {}
    for workload in WORKLOADS:
        speedup[workload] = {}
        for mode in MODES:
            w = raw["windows"][workload]["serial"] / raw["windows"][workload][mode]
            u = raw["ubuntu"][workload]["serial"] / raw["ubuntu"][workload][mode]
            speedup[workload][mode] = {"windows": round(w, 2), "ubuntu": round(u, 2), "min": round(min(w, u), 2), "max": round(max(w, u), 2)}
    payload = {
        "settings": {
            "windows": win["settings"], "ubuntu": ubu["settings"],
            "tasks": win["settings"]["tasks"], "workers": win["settings"]["workers"],
            "repeat": win["settings"]["repeat"], "wait_delay": win["settings"]["wait_delay"],
            "cpu_inner": win["settings"]["cpu_inner"], "cpu_count": win["settings"]["cpu_count"],
        },
        "checksum": {"wait": win["checksum"]["serial"]["wait"], "cpu": win["checksum"]["serial"]["cpu"], "mismatches": win["checksum"]["mismatches"] + ubu["checksum"]["mismatches"]},
        "worker_counts": worker_counts,
        "speedup": speedup,
        "raw_seconds": raw,
    }
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checksum": payload["checksum"], "worker_counts": worker_counts, "speedup": speedup}, indent=2))


if __name__ == "__main__":
    main()
