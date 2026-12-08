"""Print the hand layer-normalisation check and a small transformer forward shape."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import transformer

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    gain = np.ones(4)
    bias = np.zeros(4)
    manual = transformer.layer_norm(transformer.LAYER_INPUT, gain, bias)
    torch_values = transformer.torch_layer_norm(transformer.LAYER_INPUT)
    print("input        ", transformer.LAYER_INPUT)
    print("manual norm  ", manual)
    print("torch norm   ", torch_values)
    print("difference   ", float(np.max(np.abs(manual - torch_values))))

    torch.manual_seed(0)
    model = transformer.TransformerRecall(hidden=8, heads=2, feed_forward=16)
    sequences = torch.rand(3, 12, 1)
    with torch.no_grad():
        output = model(sequences)
    print("output shape ", tuple(output.shape))
    print("parameters   ", sum(parameter.numel() for parameter in model.parameters()))

    payload = {
        "input": transformer.LAYER_INPUT.tolist(),
        "manual": manual.tolist(),
        "torch": torch_values.tolist(),
        "difference": float(np.max(np.abs(manual - torch_values))),
        "output_shape": list(output.shape),
        "parameters_small": sum(parameter.numel() for parameter in model.parameters()),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
