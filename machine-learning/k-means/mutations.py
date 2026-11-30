"""Re-apply plausible mistakes to kmeans.py and check the tests catch each.

Each mutant is written to a temporary copy of this folder; the original files
are never modified. A mutant that hangs counts as caught.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (description, file, original text, mutated text)
MUTANTS = [
    (
        "Manhattan distance instead of squared Euclidean",
        "kmeans.py",
        'out: FloatArray = np.einsum("ijk,ijk->ij", diff, diff)',
        "out: FloatArray = np.abs(diff).sum(axis=2)",
    ),
    (
        "k-means++ weights by D, not D squared",
        "kmeans.py",
        "rng.choice(n, p=d2 / total)",
        "rng.choice(n, p=np.sqrt(d2) / np.sqrt(d2).sum())",
    ),
    (
        "k-means++ draws uniformly",
        "kmeans.py",
        "rng.choice(n, p=d2 / total)",
        "rng.choice(n)",
    ),
    (
        "k-means++ forgets earlier centres",
        "kmeans.py",
        "d2 = np.minimum(d2, squared_distances(X, centers[j : j + 1])[:, 0])",
        "d2 = squared_distances(X, centers[j : j + 1])[:, 0]",
    ),
    (
        "random init samples with replacement",
        "kmeans.py",
        "size=k, replace=False",
        "size=k, replace=True",
    ),
    (
        "means divided by count + 1",
        "kmeans.py",
        "return sums / np.maximum(counts, 1)[:, None]",
        "return sums / (counts + 1)[:, None]",
    ),
    (
        "empty cluster takes the nearest row",
        "kmeans.py",
        'far = np.argsort(-d2_min, kind="stable")',
        'far = np.argsort(d2_min, kind="stable")',
    ),
    (
        "relocated row stays in its old cluster",
        "kmeans.py",
        "        sums[donor] -= X[row]\n        counts[donor] -= 1\n",
        "",
    ),
    (
        "relocation empties a one-member cluster",
        "kmeans.py",
        "        while counts[owner[far[position]]] <= 1:\n",
        "        while counts[owner[far[position]]] < 1:\n",
    ),
    (
        "tolerance not scaled by the data's variance",
        "kmeans.py",
        "tol_abs = tol * float(np.mean(np.var(X, axis=0)))",
        "tol_abs = tol",
    ),
    (
        "no final assignment after an early stop",
        "kmeans.py",
        "    # the centres moved after the last assignment, so assign once more\n    d2 = squared_distances(X, C)\n",
        "",
    ),
    (
        "n_init keeps the worst run",
        "kmeans.py",
        "run.inertia < best.inertia",
        "run.inertia > best.inertia",
    ),
    (
        "predict picks the farthest centre",
        "kmeans.py",
        "            .argmin(axis=1)",
        "            .argmax(axis=1)",
    ),
]


def run(description: str, file: str, old: str, new: str) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "k-means"
        shutil.copytree(
            HERE,
            work,
            ignore=shutil.ignore_patterns("__pycache__", "results", ".*cache"),
        )
        source = work / file
        text = source.read_text()
        if text.count(old) != 1:
            raise SystemExit(f"mutant '{description}': pattern not found exactly once")
        source.write_text(text.replace(old, new))
        try:
            result = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                check=False,
                cwd=work,
                capture_output=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return True
        return result.returncode != 0


caught = 0
for description, file, old, new in MUTANTS:
    killed = run(description, file, old, new)
    caught += killed
    print(f"{'caught' if killed else 'MISSED':6}  {description}")
print(f"\n{caught} of {len(MUTANTS)} mutants caught")
sys.exit(0 if caught == len(MUTANTS) else 1)
