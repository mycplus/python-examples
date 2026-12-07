"""Print the hand attention computation and its PyTorch agreement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import attention

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    result = attention.attention(attention.QUERY, attention.KEY, attention.VALUE)
    print("scores")
    print(result["scores"])
    print("weights")
    print(result["weights"])
    print("output")
    print(result["output"])
    torch_weights, torch_output = attention.torch_attention(
        attention.QUERY, attention.KEY, attention.VALUE
    )
    print("torch weights")
    print(torch_weights)
    print("torch output")
    print(torch_output)
    print("weight difference", float(np.max(np.abs(result["weights"] - torch_weights))))
    print("output difference", float(np.max(np.abs(result["output"] - torch_output))))

    dimension = 64
    query = np.ones((1, dimension))
    key = np.vstack([np.full(dimension, 0.3125), np.zeros(dimension)])
    value = np.array([[1.0], [0.0]])
    unscaled = attention.attention(query, key, value, scale=False)
    scaled = attention.attention(query, key, value, scale=True)
    print("\n64 dimensions, dot products 20 and 0")
    print("weights without scaling", unscaled["weights"])
    print("rounded unscaled", f"{float(unscaled['weights'][0, 0]):.4f}", f"{float(unscaled['weights'][0, 1]):.3e}")
    print("rounded scaled  ", f"{float(scaled['weights'][0, 0]):.4f}", f"{float(scaled['weights'][0, 1]):.4f}")
    print("weights rounded", np.round(result["weights"], 4))
    print("output rounded", np.round(result["output"], 4))
    print("weights with scaling   ", scaled["weights"])

    payload = {
        "scores": result["scores"].tolist(),
        "weights": result["weights"].tolist(),
        "output": result["output"].tolist(),
        "torch_weights": torch_weights.tolist(),
        "torch_output": torch_output.tolist(),
        "weight_difference": float(np.max(np.abs(result["weights"] - torch_weights))),
        "output_difference": float(np.max(np.abs(result["output"] - torch_output))),
        "unscaled_weights": unscaled["weights"].tolist(),
        "scaled_weights": scaled["weights"].tolist(),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
