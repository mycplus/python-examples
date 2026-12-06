"""A 2-2-1 network computed by hand, in NumPy and in PyTorch, with one SGD step."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

RESULTS = Path(__file__).resolve().parent / "results"
CPP = Path(__file__).resolve().parent / "cpp"
if not CPP.exists():
    CPP = Path(__file__).resolve().parent.parent / "cpp"

PARAMS = {
    "w1": np.array([[0.5, -0.3], [0.8, 0.2]]),
    "b1": np.array([0.1, -0.2]),
    "w2": np.array([[1.2], [-0.7]]),
    "b2": np.array([0.05]),
}
INPUT = np.array([1.0, 0.5])
TARGET = 1.0
LEARNING_RATE = 0.1


def sigmoid(value: np.ndarray | float):
    return 1.0 / (1.0 + np.exp(-value))


def forward_numpy(params: dict[str, np.ndarray], x: np.ndarray) -> dict[str, np.ndarray]:
    hidden_linear = x @ params["w1"] + params["b1"]
    hidden = np.maximum(hidden_linear, 0.0)
    output_linear = hidden @ params["w2"] + params["b2"]
    output = sigmoid(output_linear)
    return {"hidden_linear": hidden_linear, "hidden": hidden, "output_linear": output_linear, "output": output}


def loss_numpy(output: np.ndarray) -> float:
    value = float(np.asarray(output).reshape(-1)[0])
    return float(-(TARGET * np.log(value) + (1 - TARGET) * np.log(1 - value)))


def torch_parameters(params: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    return {
        name: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for name, value in params.items()
    }


def forward_torch(tensors: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    hidden = torch.relu(x @ tensors["w1"] + tensors["b1"])
    return torch.sigmoid(hidden @ tensors["w2"] + tensors["b2"])


def finite_difference(loss, tensors: dict[str, torch.Tensor], epsilon: float = 1e-5) -> dict[str, np.ndarray]:
    out = {}
    for name, tensor in tensors.items():
        numeric = np.zeros_like(tensor.detach().numpy())
        for index in np.ndindex(tensor.shape):
            with torch.no_grad():
                original = float(tensor[index])
                tensor[index] = original + epsilon
            plus = float(loss().detach())
            with torch.no_grad():
                tensor[index] = original - epsilon
            minus = float(loss().detach())
            with torch.no_grad():
                tensor[index] = original
            numeric[index] = (plus - minus) / (2 * epsilon)
        out[name] = numeric
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    numpy_forward = forward_numpy(PARAMS, INPUT)
    print("forward, NumPy")
    print(f"  hidden linear {numpy_forward['hidden_linear']}")
    print(f"  hidden relu   {numpy_forward['hidden']}")
    print(f"  output linear {float(numpy_forward['output_linear'][0]):.12f}")
    print(f"  output        {float(numpy_forward['output'][0]):.12f}")
    print(f"  loss          {loss_numpy(numpy_forward['output']):.12f}")

    tensors = torch_parameters(PARAMS)
    x = torch.tensor(INPUT, dtype=torch.float64)
    y = torch.tensor([TARGET], dtype=torch.float64)
    output = forward_torch(tensors, x)
    loss = -(y * torch.log(output) + (1 - y) * torch.log(1 - output)).sum()
    print("\nforward, PyTorch")
    print(f"  output        {float(output.item()):.12f}")
    print(f"  loss          {float(loss.item()):.12f}")

    loss.backward()
    analytic = {name: tensor.grad.detach().numpy().copy() for name, tensor in tensors.items()}
    numeric = finite_difference(lambda: -(y * torch.log(forward_torch(tensors, x)) + (1 - y) * torch.log(1 - forward_torch(tensors, x))).sum(), tensors)
    errors = {name: float(np.max(np.abs(analytic[name] - numeric[name]))) for name in tensors}
    print("\ngradient check, autograd against central differences")
    for name, error in errors.items():
        print(f"  {name:<3} max absolute difference {error:.3e}")

    with torch.no_grad():
        for tensor in tensors.values():
            tensor -= LEARNING_RATE * tensor.grad
    deltas = {name: (tensors[name].detach().numpy() - PARAMS[name]) for name in tensors}
    expected = {name: -LEARNING_RATE * analytic[name] for name in tensors}
    update_errors = {
        name: float(np.max(np.abs(deltas[name] - expected[name]))) for name in tensors
    }
    print("\nSGD step, learning rate 0.1")
    for name in tensors:
        print(f"  {name:<3} delta {deltas[name].ravel()}")

    payload = {
        "params": {name: value.tolist() for name, value in PARAMS.items()},
        "input": INPUT.tolist(),
        "target": TARGET,
        "learning_rate": LEARNING_RATE,
        "numpy_output": float(numpy_forward["output"][0]),
        "numpy_loss": loss_numpy(numpy_forward["output"]),
        "torch_output": float(output.item()),
        "torch_loss": float(loss.item()),
        "gradient_errors": errors,
        "update_errors": update_errors,
        "deltas": {name: delta.tolist() for name, delta in deltas.items()},
    }
    (RESULTS / "tiny.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    CPP.mkdir(parents=True, exist_ok=True)
    lines = [
        "2 2 1",
        *[f"{value:.17g}" for value in PARAMS["w1"].ravel()],
        *[f"{value:.17g}" for value in PARAMS["b1"]],
        *[f"{value:.17g}" for value in PARAMS["w2"].ravel()],
        f"{float(PARAMS['b2'][0]):.17g}",
        *[f"{value:.17g}" for value in INPUT],
        f"{float(numpy_forward['output'][0]):.17g}",
    ]
    (CPP / "params.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nwrote tiny.json and cpp/params.txt")


if __name__ == "__main__":
    main()
