"""Compare the timing ratios of experiments.py over every recorded run: CI, Windows desktop and Ubuntu."""

from __future__ import annotations

import ast
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def from_capture(path: Path) -> list[float]:
    raw = path.read_bytes()
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8")
    rows = {m[1]: ast.literal_eval(m[2]) for m in re.finditer(r"^(squares|sum|file) (\{.*\})\s*$", text, re.MULTILINE)}
    return [rows["squares"]["loop_ms"], rows["squares"]["comp_ms"], rows["sum"]["generator_ms"], rows["sum"]["list_ms"],
            rows["file"]["stream_ms"], rows["file"]["readlines_ms"]]


def from_ci(line: str) -> list[float]:
    pairs = re.findall(r"([\d.]+) / ([\d.]+)", line)
    return [float(x) for pair in (pairs[0], pairs[1], pairs[3]) for x in pair]


def main() -> None:
    runs = {p.name: from_capture(p) for p in sorted(RESULTS.glob("experiments*.txt"))}
    for line in (RESULTS / "ci-runner.txt").read_text(encoding="utf-8").splitlines():
        if re.match(r"\d{12} ", line):
            runs["ci " + line.split()[1] + " " + line.split()[2]] = from_ci(line)
    lines = [f"{len(runs)} runs of experiments.py (best of 3 each)"]
    table = []
    for name, (loop, comp, gen, whole, stream, read) in runs.items():
        table.append((loop / comp, whole / gen, read / stream))
        lines.append(f"{name}: loop/comprehension {loop / comp:.2f}, list sum/generator sum {whole / gen:.2f}, read all/stream {read / stream:.2f}")
    for index, name in enumerate(("loop/comprehension", "list sum/generator sum", "read all/stream")):
        column = [row[index] for row in table]
        lines.append(f"range {name}: {min(column):.2f} to {max(column):.2f}, above 1 in {sum(x > 1 for x in column)} of {len(column)}")
    (RESULTS / "run-ratios.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
