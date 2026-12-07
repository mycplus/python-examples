"""Print the hand LSTM step and compare it with PyTorch's LSTMCell."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import lstm

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    results = lstm.step(lstm.TINY, lstm.INPUT, lstm.STATE, lstm.STATE)
    print("hand step")
    for name, value in results.items():
        print(f"  {name:<9} {value}")
    torch_hidden, torch_cell = lstm.torch_step(
        lstm.TINY, lstm.INPUT, lstm.STATE, lstm.STATE
    )
    print(f"torch hidden {torch_hidden}")
    print(f"torch cell   {torch_cell}")
    print(f"hidden difference {float(np.max(np.abs(results['hidden'] - torch_hidden))):.3e}")
    print(f"cell difference {float(np.max(np.abs(results['cell'] - torch_cell))):.3e}")

    payload = {
        "gates": {
            name: value.tolist()
            for name, value in results.items()
            if name in ("input", "forget", "candidate", "output")
        },
        "cell": results["cell"].tolist(),
        "hidden": results["hidden"].tolist(),
        "torch_cell": torch_cell.tolist(),
        "hidden_difference": float(np.max(np.abs(results["hidden"] - torch_hidden))),
        "cell_difference": float(np.max(np.abs(results["cell"] - torch_cell))),
    }
    (RESULTS / "tiny.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote tiny.json")


if __name__ == "__main__":
    main()
