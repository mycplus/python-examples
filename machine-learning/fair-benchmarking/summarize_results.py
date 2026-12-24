"""Compare Windows and Ubuntu benchmark captures and compute timing ratios."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODELS = ("logistic", "knn", "tree")


def main() -> None:
    win = json.loads((RESULTS / "benchmark-windows.json").read_text(encoding="utf-8"))
    ubu = json.loads((RESULTS / "benchmark-ubuntu.json").read_text(encoding="utf-8"))
    result_keys = ("dataset", "budget", "split_sizes", "per_split", "summary")
    differences = [key for key in result_keys if win[key] != ubu[key]]
    ratios = {}
    for label, payload in (("windows", win), ("ubuntu", ubu)):
        times = {name: payload["timing"]["by_model"][name]["seconds"] for name in MODELS}
        fastest = min(times.values())
        ratios[label] = {name: round(times[name] / fastest, 2) for name in MODELS}
    timing_ratio = {name: {"windows": ratios["windows"][name], "ubuntu": ratios["ubuntu"][name], "min": min(ratios["windows"][name], ratios["ubuntu"][name]), "max": max(ratios["windows"][name], ratios["ubuntu"][name])} for name in MODELS}
    payload = {
        "identical_results": not differences,
        "result_differences": differences,
        "cross_system": {"windows": "Windows 11, Python 3.14.6", "ubuntu": "Ubuntu 24.04.5, Python 3.12.3"},
        "timing_ratio_to_fastest": timing_ratio,
        "timing_seconds": {"windows": {name: win["timing"]["by_model"][name]["seconds"] for name in MODELS}, "ubuntu": {name: ubu["timing"]["by_model"][name]["seconds"] for name in MODELS}},
        "timing_range": {name: {"min": round(min(win["timing"]["by_model"][name]["seconds"], ubu["timing"]["by_model"][name]["seconds"]), 6), "max": round(max(win["timing"]["by_model"][name]["seconds"], ubu["timing"]["by_model"][name]["seconds"]), 6)} for name in MODELS},
        "dataset": win["dataset"],
        "budget": {key: win["budget"][key] for key in win["budget"] if key != "grids"},
        "grids": win["budget"]["grids"],
        "per_split": win["per_split"],
        "summary": win["summary"],
        "timing_repeat": win["timing"]["repeat"],
    }
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("results identical:", not differences, "differences:", differences)
    print("timing ratios:", timing_ratio)
    print("timing seconds:", payload["timing_seconds"])
    for pair in payload["summary"]["pairs"]:
        print(pair)


if __name__ == "__main__":
    main()
