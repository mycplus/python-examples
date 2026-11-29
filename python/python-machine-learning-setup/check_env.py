"""Report this environment and train one small model.

Run it after installing the pinned packages. It prints the Python build, the
platform, the installed versions, any mismatch against the pins, and the
accuracy of a ten-line model on the bundled iris data.
"""

from __future__ import annotations

import platform
import sys
from importlib import metadata

PINNED = {
    "numpy": "2.5.5",
    "scikit-learn": "1.9.1",
}


def versions() -> dict[str, str]:
    """Installed versions of the packages this project depends on."""
    installed: dict[str, str] = {}
    for package in PINNED:
        try:
            installed[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed[package] = "not installed"
    return installed


def mismatches(installed: dict[str, str]) -> list[str]:
    """Pins that do not match what is installed, as readable lines."""
    return [
        f"{package}: pinned {PINNED[package]}, found {installed.get(package, 'not installed')}"
        for package in PINNED
        if installed.get(package) != PINNED[package]
    ]


def first_model() -> float:
    """Ten lines: load, split, fit, score."""
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features, target = load_iris(return_X_y=True)
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=0.25, random_state=0, stratify=target
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return float(model.fit(train_x, train_y).score(test_x, test_y))


def main() -> int:
    installed = versions()
    print(f"python        {sys.version.split()[0]} ({platform.python_implementation()})")
    print(f"platform      {platform.system()} {platform.release()} ({platform.machine()})")
    for package, version in installed.items():
        print(f"{package:<13} {version}")
    problems = mismatches(installed)
    if problems:
        print("pin check     mismatch")
        for line in problems:
            print(f"              {line}")
        return 1
    print("pin check     all packages match requirements.txt")
    accuracy = first_model()
    print(f"first model   iris accuracy {accuracy:.4f} on 38 held-out rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
