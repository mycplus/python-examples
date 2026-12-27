"""Derive the article's test, fixture and coverage numbers from the captures."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
THIS = HERE / "tests"


def main() -> None:
    suffix = "ubuntu" if len(sys.argv) > 1 and sys.argv[1] == "ubuntu" else "windows"

    def name(base: str) -> str:
        return f"{base}-{suffix}.txt" if suffix == "ubuntu" else f"{base}.txt"

    def jname(base: str) -> str:
        return f"{base}-{suffix}.json" if suffix == "ubuntu" else f"{base}.json"

    collect = (RESULTS / name("collect")).read_text(encoding="utf-8")
    baseline = (RESULTS / name("baseline")).read_text(encoding="utf-8")
    tests = (RESULTS / name("tests")).read_text(encoding="utf-8")
    counts = json.loads((RESULTS / jname("fixture-counts")).read_text(encoding="utf-8"))
    before = json.loads((RESULTS / jname("coverage-before")).read_text(encoding="utf-8"))["totals"]
    after = json.loads((RESULTS / jname("coverage")).read_text(encoding="utf-8"))["totals"]
    functions = sum(len(re.findall(r"(?m)^def test_", path.read_text(encoding="utf-8"))) for path in sorted(THIS.glob("test_*.py")))
    cases_by_file: dict[str, int] = {}
    for node in collect.splitlines():
        if "::" in node and node.startswith("tests/"):
            file = node.split("::", 1)[0]
            cases_by_file[file] = cases_by_file.get(file, 0) + 1
    functions_by_file = {
        path.name: len(re.findall(r"(?m)^def test_", path.read_text(encoding="utf-8")))
        for path in sorted(THIS.glob("test_*.py"))
    }
    collected = int(re.search(r"(\d+) tests collected", collect).group(1))
    baseline_passed = int(re.search(r"(\d+) passed", baseline).group(1))
    baseline_deselected = int(re.search(r"(\d+) deselected", baseline).group(1))
    full_passed = int(re.search(r"(\d+) passed", tests).group(1))
    payload = {
        "suffix": suffix,
        "tests_collected": collected,
        "test_functions": functions,
        "cases_by_file": cases_by_file,
        "functions_by_file": functions_by_file,
        "baseline_passed": baseline_passed,
        "baseline_deselected": baseline_deselected,
        "full_passed": full_passed,
        "fixture_setups": counts["setups"],
        "fixture_usage": counts["usage"],
        "fixture_setups_total": counts["setups"]["fresh_scores"] + counts["setups"]["module_rows"] + counts["setups"]["session_settings"],
        "fixture_requests_total": counts["usage"]["fresh_scores"] + counts["usage"]["module_rows"] + counts["usage"]["session_settings"],
        "before": {
            "covered_lines": before["covered_lines"], "statements": before["num_statements"],
            "covered_branches": before["covered_branches"], "branches": before["num_branches"],
            "line_percent": round(before["covered_lines"] / before["num_statements"] * 100, 2),
            "branch_percent": round(before["covered_branches"] / before["num_branches"] * 100, 2),
            "combined_percent": round(before["percent_covered"], 2),
        },
        "after": {
            "covered_lines": after["covered_lines"], "statements": after["num_statements"],
            "covered_branches": after["covered_branches"], "branches": after["num_branches"],
            "line_percent": round(after["covered_lines"] / after["num_statements"] * 100, 2),
            "branch_percent": round(after["covered_branches"] / after["num_branches"] * 100, 2),
            "combined_percent": round(after["percent_covered"], 2),
        },
    }
    out = RESULTS / ("summary-ubuntu.json" if suffix == "ubuntu" else "summary.json")
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    subprocess.run([sys.executable, "-m", "pytest", "-q", "more_tests"], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
