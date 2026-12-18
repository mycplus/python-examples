"""Hand arithmetic: one learning-rate sequence and three steps on a 2D quadratic."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def quadratic_history():
    w = [2.0, 1.0]
    history = []
    for step in range(4):
        loss = w[0] ** 2 + 2 * w[1] ** 2
        history.append((step, [round(value, 6) for value in w], round(loss, 6)))
        grad = [2 * w[0], 4 * w[1]]
        w = [w[0] - 0.1 * grad[0], w[1] - 0.1 * grad[1]]
    return history


def main() -> None:
    print("--- f(w) = w^2, start w = 1 ---")
    for lr in (0.1, 0.9, 1.0, 1.1):
        w = 1.0
        rows = []
        for step in range(1, 4):
            w = w - lr * 2 * w
            rows.append((step, round(w, 6), round(w * w, 6)))
        print("lr", lr, rows)

    print("--- f(w) = w1^2 + 2 w2^2, start (2, 1), lr = 0.1 ---")
    history = quadratic_history()
    print(history)

    payload = {"w2": {}, "quadratic": history}
    for lr in (0.1, 0.9, 1.0, 1.1):
        w = 1.0
        values = []
        for step in range(1, 4):
            w = w - lr * 2 * w
            values.append(round(w, 6))
        payload["w2"][str(lr)] = values
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
