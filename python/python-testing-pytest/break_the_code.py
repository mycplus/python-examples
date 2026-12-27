"""How good are the tests? Break gradebook.py in many small ways and count how often a test notices.

Three suites are compared: the 54 tests with every assertion removed, the tests without the one row that
covers the second half of an `or`, and all 54 tests. Coverage is 100 percent for each of them. Everything runs in a temporary copy of this folder.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWAPS = {ast.GtE: ast.Gt, ast.Gt: ast.GtE, ast.LtE: ast.Lt, ast.Lt: ast.LtE, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}


def changes(source: str) -> list[tuple[str, str]]:
    """One small change per version: another comparison, operator, number, or/and, a dropped `not`, or half a condition."""
    found = []
    size = len(list(ast.walk(ast.parse(source))))
    for index in range(size):
        for option in range(3):
            tree = ast.parse(source)
            node = list(ast.walk(tree))[index]
            before = ast.unparse(node) if isinstance(node, ast.expr) else ""
            if isinstance(node, ast.Compare) and option < len(node.ops) and type(node.ops[option]) in SWAPS:
                node.ops[option] = SWAPS[type(node.ops[option])]()
            elif isinstance(node, ast.BoolOp) and option == 0:
                node.op = ast.And() if isinstance(node.op, ast.Or) else ast.Or()
            elif isinstance(node, ast.BoolOp) and option <= len(node.values):
                del node.values[option - 1]
            elif isinstance(node, ast.BinOp) and option == 0 and isinstance(node.op, (ast.Mult, ast.Div)):
                node.op = ast.Div() if isinstance(node.op, ast.Mult) else ast.Mult()
            elif isinstance(node, ast.Constant) and option == 0 and type(node.value) in (int, float):
                node.value += 1
            elif isinstance(node, ast.UnaryOp) and option == 0 and isinstance(node.op, ast.Not):
                node.op = ast.UAdd()
                node.operand = ast.Call(ast.Name("bool", ast.Load()), [node.operand], [])
            else:
                continue
            found.append((f"line {node.lineno}: {before} -> {ast.unparse(node)}", ast.unparse(tree)))
    return found


class WithoutChecks(ast.NodeTransformer):
    """Keep every call of the tests but remove what they check."""

    def visit_Assert(self, node: ast.Assert) -> ast.stmt:
        return ast.Pass() if "error.value" in ast.unparse(node) else ast.Expr(node.test)

    def visit_With(self, node: ast.With) -> ast.With:
        self.generic_visit(node)
        for item in node.items:
            if "raises" in ast.unparse(item.context_expr):
                item.context_expr = ast.parse("__import__('contextlib').suppress(Exception)", mode="eval").body
                item.optional_vars = None
        return node


def pytest_run(folder: Path, *options: str) -> subprocess.CompletedProcess:
    command = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", *options]
    return subprocess.run(command, check=False, cwd=folder, capture_output=True, text=True, timeout=120)


def coverage(folder: Path, *options: str) -> dict[str, object]:
    out = pytest_run(folder, "--cov=gradebook", "--cov-branch", "--cov-report=json:coverage.json", *options)
    totals = json.loads((folder / "coverage.json").read_text(encoding="utf-8"))["totals"]
    return {
        "result": re.search(r"\d+ (passed|failed).*? in", out.stdout).group(0)[:-3],
        "lines": f"{totals['covered_lines']} of {totals['num_statements']}",
        "branches": f"{totals['covered_branches']} of {totals['num_branches']}",
        "percent": round(totals["percent_covered"], 1),
    }


def copy_of(folder: Path, name: str) -> Path:
    target = folder / name
    shutil.copytree(HERE, target, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".coverage", "results"))
    return target


SHARED = """
import pytest

@pytest.fixture(scope="module")
def scores():
    return [72, 84, 96]

def test_add_a_score(scores):
    scores.append(60)
    assert len(scores) == 4

def test_highest_score_comes_last(scores):
    assert scores[-1] == 96
"""


def shared_fixture(folder: Path) -> dict[str, str]:
    """One list shared by two tests: the second passes alone and fails after the first."""
    (folder / "test_shared.py").write_text(SHARED, encoding="utf-8")
    out = {}
    for label, options in (("both tests", []), ("second test alone", ["-k", "highest"])):
        out[label] = re.search(r"\d+ (failed|passed).*? in", pytest_run(folder, "test_shared.py", *options).stdout).group(0)[:-3]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/break-the-code.json")
    args = parser.parse_args()
    data: dict[str, object] = {"python": sys.version.split()[0]}
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        fixed = (HERE / "gradebook.py").read_text(encoding="utf-8")
        old = fixed.replace('"utf-8-sig"', '"utf-8"').replace("average = round(mean(values), 2)", "average = mean(values)").replace('"mean": average,', '"mean": round(average, 2),')

        with_bugs = copy_of(folder, "with-bugs")
        (with_bugs / "gradebook.py").write_text(old, encoding="utf-8")
        data["two bugs in the code, 54 tests"] = coverage(with_bugs, "tests")
        data["two bugs in the code, new tests"] = re.search(r"\d+ failed.*? in", pytest_run(with_bugs, "more_tests").stdout).group(0)[:-3]

        half = copy_of(folder, "half-a-condition")
        grades = half / "tests" / "test_grades.py"
        text = grades.read_text(encoding="utf-8")
        row = '        ([80], [1, 2], "same length"),\n'
        assert text.count(row) == 1
        grades.write_text(text.replace(row, ""), encoding="utf-8")
        data["no test for the second half of an or"] = coverage(half, "tests")

        silent = copy_of(folder, "silent")
        for path in (silent / "tests").glob("test_*.py"):
            path.write_text(ast.unparse(ast.fix_missing_locations(WithoutChecks().visit(ast.parse(path.read_text(encoding="utf-8"))))), encoding="utf-8")
        data["tests without assertions"] = coverage(silent, "tests")

        data["fixture shared by a module"] = shared_fixture(folder)

        versions = changes(fixed)
        full = copy_of(folder, "full")
        suites = {"tests without assertions": (silent, ["tests"]), "53 tests": (half, ["tests"]), "54 tests": (full, ["tests"])}
        data["broken versions"] = {"number": len(versions), "noticed": {}, "missed by 53 tests": []}
        for suite, (where, targets) in suites.items():
            assert pytest_run(where, *targets).returncode == 0, f"{suite} must pass on the correct program"
            noticed = 0
            for label, code in versions:
                (where / "gradebook.py").write_text(code, encoding="utf-8")
                if pytest_run(where, "-x", *targets).returncode != 0:
                    noticed += 1
                elif suite == "53 tests":
                    data["broken versions"]["missed by 53 tests"].append(label)
            (where / "gradebook.py").write_text(fixed, encoding="utf-8")
            data["broken versions"]["noticed"][suite] = noticed
            print(f"{suite}: {noticed} of {len(versions)} broken versions noticed", flush=True)
    Path(args.out).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for key, value in data.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
